"""Fake providers and one-request gateway runs, shared by the tests that check what a request costs."""

import re
from dataclasses import dataclass
from typing import Callable, Union

import httpx

from gateway.main import create_app
from gateway.upstream.client import AsyncUpstreamClient

PRIMARY, FALLBACK = "mock-groq-primary", "mock-together-fallback"

MALFORMED = "malformed"
"""A 200 reply with no list of choices, which the gateway cannot use."""

# A provider's reply: an HTTP status, MALFORMED, or an httpx error class the call raises.
Outcome = Union[int, str, type[httpx.HTTPError]]

_SAMPLE = re.compile(r"^(\w+)\{(.*)\} (\S+)$", re.MULTILINE)


def sse_reply(*, drop: bool) -> httpx.Response:
    async def body():
        yield b'data: {"choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": null}]}\n\n'
        if drop:
            raise httpx.ReadError("upstream socket reset")
        yield b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'

    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body())


def reply(outcome: Outcome, stream: bool, request: httpx.Request) -> httpx.Response:
    if isinstance(outcome, type):
        raise outcome(f"upstream {outcome.__name__}", request=request)
    if outcome == MALFORMED:
        return httpx.Response(200, json={"choices": None})
    if outcome != 200:
        return httpx.Response(outcome, json={"error": {"message": f"upstream {outcome}"}})
    if stream:
        return sse_reply(drop=False)
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]})


def routed(primary: Outcome, fallback: Outcome, stream: bool) -> Callable[[httpx.Request], httpx.Response]:
    """A transport handler that gives each provider its own outcome."""
    return lambda request: reply(fallback if ":8002" in str(request.url) else primary, stream, request)


def samples(metrics_text: str, name: str) -> dict[str, float]:
    """The metric's samples, keyed by their label string as Prometheus prints it."""
    return {labels: float(value) for metric, labels, value in _SAMPLE.findall(metrics_text) if metric == name}


def total(metrics_text: str, name: str, **labels: str) -> float:
    """The sum of the metric's samples that carry all the given labels."""
    wanted = {f'{key}="{value}"' for key, value in labels.items()}
    return sum(value for label_text, value in samples(metrics_text, name).items() if wanted <= set(label_text.split(",")))


@dataclass
class Posted:
    response: httpx.Response
    level_before: float
    level: float
    requests: dict[str, float]
    """llm_requests_total increments, keyed by label string."""
    tokens: float
    """The llm_tokens_total increment for the payload's model."""


async def post_once(settings, upstream, payload, *, tripped=(), held=0, warm_up=False) -> Posted:
    """POST once, with `held` tokens already in the client's bucket and the `tripped` circuits open.

    The bucket does not drain and the cache is off. `warm_up` sends the payload once beforehand.
    """
    gateway = create_app(
        settings=settings.model_copy(update={"cache_enabled": False}),
        client=AsyncUpstreamClient(transport=httpx.MockTransport(upstream)),
    )
    ctx = gateway.state.ctx
    ctx.limiter.leak_rate = 1e-9
    for name in tripped:
        breaker = ctx.registry.get_provider(name).circuit_breaker
        breaker.recovery_timeout = 60.0
        await breaker.trip_manually()
    if held:
        await ctx.limiter.acquire("test-client", held)
    auth = {"Authorization": "Bearer test-client"}
    transport = httpx.ASGITransport(app=gateway, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        if warm_up:
            assert (await c.post("/v1/chat/completions", json=payload, headers=auth)).status_code == 200, (
                "the warm-up is served"
            )
        level_before = (await c.get("/v1/rate-limiter/status", headers=auth)).json()["bucket"]["level"]
        before = (await c.get("/metrics")).text
        resp = await c.post("/v1/chat/completions", json=payload, headers=auth)
        level = (await c.get("/v1/rate-limiter/status", headers=auth)).json()["bucket"]["level"]
        after = (await c.get("/metrics")).text
    counts_before = samples(before, "llm_requests_total")
    requests = {
        labels: value - counts_before.get(labels, 0.0)
        for labels, value in samples(after, "llm_requests_total").items()
        if value != counts_before.get(labels, 0.0)
    }
    tokens = total(after, "llm_tokens_total", model=payload["model"]) - total(
        before, "llm_tokens_total", model=payload["model"]
    )
    return Posted(resp, level_before, level, requests, tokens)
