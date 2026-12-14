"""Async HTTP Client for Upstream LLM Providers.

Holds one pooled httpx.AsyncClient, sends chat completion requests to the providers, and turns
network and HTTP errors into the Upstream*Error classes below.
"""

import json
from typing import Any, AsyncIterator, Dict, Optional
import httpx
from gateway.circuit_breaker.provider_registry import ProviderInfo
from gateway.schemas.openai import ChatCompletionRequest


class UpstreamException(Exception):
    def __init__(self, provider: str, status_code: Optional[int], message: str):
        self.provider = provider
        self.status_code = status_code
        self.message = message
        super().__init__(f"[{provider}] HTTP {status_code or 'ERR'}: {message}")


class UpstreamConnectionError(UpstreamException):
    """Network connection failure, DNS failure, or timeout.

    `reached_provider` is False when the request never left the gateway: no connection was made,
    or none was free in the pool. The provider then cannot have started a completion for it.
    """
    def __init__(self, provider: str, message: str, reached_provider: bool = True):
        super().__init__(provider, None, message)
        self.reached_provider = reached_provider


class UpstreamRateLimitedError(UpstreamException):
    """HTTP 429 Too Many Requests from upstream."""
    def __init__(self, provider: str, message: str):
        super().__init__(provider, 429, message)


class UpstreamServerError(UpstreamException):
    """HTTP 5xx Server Error from upstream."""
    def __init__(self, provider: str, status_code: int, message: str):
        super().__init__(provider, status_code, message)


class UpstreamMalformedReplyError(UpstreamServerError):
    """A 2xx reply whose body the gateway cannot use. The provider still generated, and may bill, it."""


class UpstreamAuthError(UpstreamException):
    """HTTP 401/403 from upstream: the provider rejected the gateway's own API key."""
    def __init__(self, provider: str, status_code: int, message: str):
        super().__init__(provider, status_code, message)


class UpstreamClientError(UpstreamException):
    """HTTP 4xx Client Error (excluding 401, 403, 429) from upstream."""
    def __init__(self, provider: str, status_code: int, message: str):
        super().__init__(provider, status_code, message)


class AsyncUpstreamClient:
    """Async HTTP client for the upstream providers, with one shared connection pool."""

    def __init__(
        self,
        max_connections: int = 500,
        max_keepalive: int = 100,
        keepalive_expiry: float = 30.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive,
            keepalive_expiry=keepalive_expiry,
        )
        self.client = httpx.AsyncClient(
            limits=limits,
            transport=transport,
            follow_redirects=True,
        )

    async def close(self) -> None:
        await self.client.aclose()

    def _prepare_headers(self, provider: ProviderInfo) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        }
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"
        return headers

    async def send_streaming_request(
        self,
        provider: ProviderInfo,
        request: ChatCompletionRequest,
    ) -> httpx.Response:
        """Initiate upstream streaming connection and return the open streaming response."""
        url = f"{provider.base_url}/chat/completions"
        headers = self._prepare_headers(provider)
        payload = request.model_dump(exclude_unset=True)
        # Ensure stream is True
        payload["stream"] = True

        timeout = httpx.Timeout(
            timeout=provider.timeout_seconds,
            connect=5.0,
        )

        req = self.client.build_request(
            "POST",
            url,
            json=payload,
            headers=headers,
            timeout=timeout,
        )

        try:
            resp = await self.client.send(req, stream=True)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            raise UpstreamConnectionError(
                provider.name, f"Connection failed: {str(exc)}", reached_provider=False
            ) from exc
        except httpx.NetworkError as exc:
            raise UpstreamConnectionError(provider.name, f"Connection failed: {str(exc)}") from exc
        except httpx.TimeoutException as exc:
            raise UpstreamConnectionError(provider.name, f"Request timed out: {str(exc)}") from exc
        except Exception as exc:
            raise UpstreamConnectionError(provider.name, f"Transport failure: {str(exc)}") from exc

        # Check status code before streaming body
        if resp.status_code >= 400:
            try:
                body_text = (await resp.aread()).decode("utf-8", errors="ignore")
            except httpx.HTTPError as exc:
                # The status line already says what failed; a lost error body must not hide it.
                body_text = f"<error body unreadable: {exc}>"
            finally:
                await resp.aclose()

            if resp.status_code == 429:
                raise UpstreamRateLimitedError(provider.name, body_text)
            elif resp.status_code >= 500:
                raise UpstreamServerError(provider.name, resp.status_code, body_text)
            elif resp.status_code in (401, 403):
                raise UpstreamAuthError(provider.name, resp.status_code, body_text)
            else:
                raise UpstreamClientError(provider.name, resp.status_code, body_text)

        return resp

    async def send_non_streaming_request(
        self,
        provider: ProviderInfo,
        request: ChatCompletionRequest,
    ) -> dict:
        """Dispatch non-streaming completion call."""
        url = f"{provider.base_url}/chat/completions"
        headers = self._prepare_headers(provider)
        payload = request.model_dump(exclude_unset=True)
        payload["stream"] = False

        timeout = httpx.Timeout(timeout=provider.timeout_seconds, connect=5.0)

        try:
            resp = await self.client.post(url, json=payload, headers=headers, timeout=timeout)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            raise UpstreamConnectionError(
                provider.name, f"Connection failed: {str(exc)}", reached_provider=False
            ) from exc
        except httpx.NetworkError as exc:
            raise UpstreamConnectionError(provider.name, f"Connection failed: {str(exc)}") from exc
        except httpx.TimeoutException as exc:
            raise UpstreamConnectionError(provider.name, f"Timeout: {str(exc)}") from exc
        except Exception as exc:
            raise UpstreamConnectionError(provider.name, f"Transport error: {str(exc)}") from exc

        if resp.status_code >= 400:
            body_text = resp.text
            if resp.status_code == 429:
                raise UpstreamRateLimitedError(provider.name, body_text)
            elif resp.status_code >= 500:
                raise UpstreamServerError(provider.name, resp.status_code, body_text)
            elif resp.status_code in (401, 403):
                raise UpstreamAuthError(provider.name, resp.status_code, body_text)
            else:
                raise UpstreamClientError(provider.name, resp.status_code, body_text)

        try:
            data = resp.json()
            # Python's parser accepts NaN, Infinity and 1e999, but the gateway's response encoder does not.
            json.dumps(data, allow_nan=False)
        except ValueError as exc:
            raise UpstreamMalformedReplyError(provider.name, resp.status_code, f"Malformed JSON body: {exc}") from exc
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not all(
            isinstance(choice, dict) and isinstance(choice.get("message"), dict) for choice in choices
        ):
            raise UpstreamMalformedReplyError(provider.name, resp.status_code, "Reply has no list of choices with messages")
        return data
