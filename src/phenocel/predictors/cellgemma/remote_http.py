"""Remote HTTP Stage 1 inference client for PhenoCel Modal serverless endpoints.

Zero-PyTorch invariant: imports ONLY Python standard library modules, ``httpx``,
``phenocel.schemas``, and ``phenocel.predictors.cellgemma.base``.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Final, Self
from urllib.parse import urlsplit, urlunsplit

import httpx

from phenocel.predictors.cellgemma.base import (
    ENV_REMOTE_TOKEN,
    ENV_REMOTE_URL,
    MODEL_ID,
    MODEL_REVISION,
    BackendUnavailableError,
    SamplingParams,
    Stage1Generation,
)
from phenocel.schemas import BackendType, QuantizationType

STAGE1_ENDPOINT_PATH: Final[str] = "/v1/generate_stage1"
HEALTH_ENDPOINT_PATH: Final[str] = "/health"

RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 502, 503, 504})
NON_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({400, 401, 403, 404, 422})

DEFAULT_TIMEOUT: Final[httpx.Timeout] = httpx.Timeout(
    connect=30.0,
    read=300.0,
    write=30.0,
    pool=30.0,
)

_VALID_QUANTIZATIONS: Final[frozenset[str]] = frozenset({"bf16", "int8", "nf4", "n/a"})


class RemoteHTTPError(BackendUnavailableError):
    """Raised when the remote Stage 1 HTTP endpoint returns an error or times out."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _reject_non_finite_constant(constant: str) -> Any:
    raise ValueError(
        f"Remote Stage 1 JSON response contains forbidden non-finite constant: {constant!r}"
    )


def _strict_json_loads(raw_text: str) -> Any:
    try:
        return json.loads(raw_text, parse_constant=_reject_non_finite_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Remote Stage 1 endpoint returned malformed JSON: {exc}") from exc


def _resolve_endpoint_urls(raw_base_url: str) -> tuple[str, str]:
    """Validate an http/https URL and resolve ``/v1/generate_stage1`` and ``/health`` URLs."""
    cleaned = raw_base_url.strip()
    if not cleaned:
        raise ValueError(
            f"RemoteHTTPBackend requires a non-empty base_url or {ENV_REMOTE_URL} env var"
        )
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(
            f"Remote endpoint URL must use http or https scheme (got {parsed.scheme!r})"
        )
    if not parsed.netloc:
        raise ValueError(f"Remote endpoint URL is missing a valid host: {cleaned!r}")
    if parsed.query or parsed.fragment:
        raise ValueError("Remote endpoint base_url must not include query parameters or fragments")

    path = parsed.path.rstrip("/")
    if path.endswith(STAGE1_ENDPOINT_PATH):
        base_path = path[: -len(STAGE1_ENDPOINT_PATH)]
        generate_path = path
    else:
        base_path = path
        generate_path = f"{base_path}{STAGE1_ENDPOINT_PATH}"
    health_path = f"{base_path}{HEALTH_ENDPOINT_PATH}"

    scheme = parsed.scheme.lower()
    generate_url = urlunsplit((scheme, parsed.netloc, generate_path, "", ""))
    health_url = urlunsplit((scheme, parsed.netloc, health_path, "", ""))
    return generate_url, health_url


def _parse_retry_after_seconds(header_value: str | None, max_delay_s: float) -> float | None:
    if header_value is None:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        delay = float(stripped)
    except ValueError:
        return None
    if not math.isfinite(delay) or delay < 0.0:
        return None
    return min(delay, max_delay_s)


def _redact_secret(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


class RemoteHTTPBackend:
    """Async ``httpx`` client for a remote ``google/cellgemma-e4b`` Stage 1 HTTP server."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        token: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: httpx.Timeout | None = None,
        max_retries: int = 3,
        base_delay_s: float = 1.0,
        max_delay_s: float = 16.0,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        model_id: str = MODEL_ID,
        model_revision: str = MODEL_REVISION,
        quantization: QuantizationType = "bf16",
        precision_warning: str | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get(ENV_REMOTE_URL, "")
        self._generate_url, self._health_url = _resolve_endpoint_urls(raw_url)

        raw_token = token if token is not None else os.environ.get(ENV_REMOTE_TOKEN)
        self._token: str | None = (
            raw_token.strip() if isinstance(raw_token, str) and raw_token.strip() else None
        )

        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be an integer >= 0 (got {max_retries!r})")
        if (
            isinstance(base_delay_s, bool)
            or not isinstance(base_delay_s, (int, float))
            or not math.isfinite(float(base_delay_s))
            or float(base_delay_s) < 0.0
        ):
            raise ValueError(f"base_delay_s must be finite and >= 0.0 (got {base_delay_s!r})")
        if (
            isinstance(max_delay_s, bool)
            or not isinstance(max_delay_s, (int, float))
            or not math.isfinite(float(max_delay_s))
            or float(max_delay_s) < float(base_delay_s)
        ):
            raise ValueError(
                f"max_delay_s must be finite and >= base_delay_s (got {max_delay_s!r})"
            )
        if not model_id.strip() or not model_revision.strip():
            raise ValueError("model_id and model_revision must be non-empty strings")
        if quantization not in _VALID_QUANTIZATIONS:
            raise ValueError(f"Unsupported quantization {quantization!r}")

        self._timeout: httpx.Timeout = DEFAULT_TIMEOUT if timeout is None else timeout
        self._client: httpx.AsyncClient | None = client
        self._owns_client: bool = client is None
        self._max_retries: int = max_retries
        self._base_delay_s: float = float(base_delay_s)
        self._max_delay_s: float = float(max_delay_s)
        self._sleep_fn: Callable[[float], Awaitable[None]] = sleep_fn

        self._model_id: str = model_id.strip()
        self._model_revision: str = model_revision.strip()
        self._quantization: QuantizationType = quantization
        self._precision_warning: str | None = (
            precision_warning.strip()
            if isinstance(precision_warning, str) and precision_warning.strip()
            else None
        )

    def __repr__(self) -> str:
        return (
            f"RemoteHTTPBackend(generate_url={self._generate_url!r}, "
            f"auth_configured={self._token is not None}, "
            f"quantization={self._quantization!r})"
        )

    @property
    def backend_type(self) -> BackendType:
        return "remote_http"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def quantization(self) -> QuantizationType:
        return self._quantization

    @property
    def precision_warning(self) -> str | None:
        return self._precision_warning

    @property
    def generate_url(self) -> str:
        return self._generate_url

    @property
    def health_url(self) -> str:
        return self._health_url

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._owns_client = True
        return self._client

    def _update_metadata_from_payload(self, payload: Mapping[str, Any]) -> None:
        raw_model_id = payload.get("model_id")
        if isinstance(raw_model_id, str) and raw_model_id.strip():
            self._model_id = raw_model_id.strip()

        raw_rev = payload.get("model_revision")
        if isinstance(raw_rev, str) and raw_rev.strip():
            self._model_revision = raw_rev.strip()

        raw_quant = payload.get("quantization")
        if raw_quant == "bf16":
            self._quantization = "bf16"
        elif raw_quant == "int8":
            self._quantization = "int8"
        elif raw_quant == "nf4":
            self._quantization = "nf4"
        elif raw_quant == "n/a":
            self._quantization = "n/a"

        if "precision_warning" in payload:
            raw_warn = payload.get("precision_warning")
            if raw_warn is None:
                self._precision_warning = None
            elif isinstance(raw_warn, str) and raw_warn.strip():
                self._precision_warning = raw_warn.strip()

    async def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        json_body: Mapping[str, Any] | None = None,
    ) -> httpx.Response:
        client = self._get_client()
        headers = self._headers()
        if json_body is not None:
            headers["Content-Type"] = "application/json"

        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=headers,
                    json=json_body,
                    timeout=self._timeout,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    delay = min(self._base_delay_s * (2**attempt), self._max_delay_s)
                    await self._sleep_fn(delay)
                    continue
                detail = _redact_secret(f"{type(exc).__name__}: {exc}", self._token)
                raise RemoteHTTPError(
                    f"Remote Stage 1 request to {url} failed after "
                    f"{attempt + 1} attempt(s): {detail}"
                ) from exc

            status = int(response.status_code)
            if 200 <= status < 300:
                return response

            if status in RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                retry_after = _parse_retry_after_seconds(
                    response.headers.get("Retry-After"), self._max_delay_s
                )
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(self._base_delay_s * (2**attempt), self._max_delay_s)
                )
                await self._sleep_fn(delay)
                continue

            snippet = _redact_secret(response.text[:300].strip(), self._token)
            raise RemoteHTTPError(
                f"Remote Stage 1 endpoint {url} returned HTTP {status}"
                + (f": {snippet}" if snippet else ""),
                status_code=status,
            )

        detail = _redact_secret(str(last_exc), self._token) if last_exc is not None else "unknown"
        raise RemoteHTTPError(f"Remote Stage 1 request to {url} failed: {detail}")

    async def healthcheck(self) -> dict[str, Any]:
        """Query ``GET /health`` on the remote endpoint and return parsed JSON metadata."""
        response = await self._request_with_retry("GET", self._health_url)
        parsed = _strict_json_loads(response.text)
        if not isinstance(parsed, dict):
            raise ValueError("Remote /health response must be a JSON object")
        self._update_metadata_from_payload(parsed)
        return dict(parsed)

    async def _post_stage1(
        self,
        prompts: Sequence[str],
        params: SamplingParams,
        *,
        req_n_repeats: int,
    ) -> list[Stage1Generation]:
        if not prompts:
            raise ValueError("prompts must be a non-empty sequence")
        prompt_list = list(prompts)
        for idx, prompt in enumerate(prompt_list):
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"prompts[{idx}] must be a non-empty string")

        payload: dict[str, Any] = {
            "prompts": prompt_list,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "max_new_tokens": params.max_new_tokens,
            "n_repeats": int(req_n_repeats),
        }
        if params.seed is not None:
            payload["seed"] = params.seed

        t0 = time.perf_counter()
        response = await self._request_with_retry("POST", self._generate_url, json_body=payload)
        wall_elapsed = float(time.perf_counter() - t0)

        parsed = _strict_json_loads(response.text)
        if not isinstance(parsed, dict):
            raise ValueError("Remote Stage 1 response must be a JSON object")

        raw_outputs = parsed.get("outputs")
        expected_len = len(prompt_list) * int(req_n_repeats)
        if not isinstance(raw_outputs, list) or len(raw_outputs) != expected_len:
            got_len = len(raw_outputs) if isinstance(raw_outputs, list) else type(raw_outputs)
            raise ValueError(
                f"Remote Stage 1 response 'outputs' must be a list of length {expected_len} "
                f"(got {got_len!r})"
            )
        outputs: list[str] = []
        for idx, item in enumerate(raw_outputs):
            if not isinstance(item, str):
                raise ValueError(
                    f"Remote Stage 1 response outputs[{idx}] must be str "
                    f"(got {type(item).__name__})"
                )
            outputs.append(item)

        self._update_metadata_from_payload(parsed)

        raw_reasons = parsed.get("finish_reasons")
        if raw_reasons is None:
            finish_reasons = ["eos"] * expected_len
        else:
            if not isinstance(raw_reasons, list) or len(raw_reasons) != expected_len:
                raise ValueError(
                    f"Remote Stage 1 response 'finish_reasons' must have length {expected_len}"
                )
            finish_reasons = []
            for idx, reason in enumerate(raw_reasons):
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(
                        f"Remote Stage 1 response finish_reasons[{idx}] must be a non-empty string"
                    )
                finish_reasons.append(reason.strip())

        raw_tokens = parsed.get("generated_tokens")
        if raw_tokens is None:
            gen_tokens: list[int | None] = [None] * expected_len
        else:
            if not isinstance(raw_tokens, list) or len(raw_tokens) != expected_len:
                raise ValueError(
                    f"Remote Stage 1 response 'generated_tokens' must have length {expected_len}"
                )
            gen_tokens = []
            for idx, tok_count in enumerate(raw_tokens):
                if tok_count is None:
                    gen_tokens.append(None)
                elif (
                    isinstance(tok_count, bool)
                    or not isinstance(tok_count, int)
                    or tok_count < 0
                ):
                    raise ValueError(
                        f"Remote Stage 1 response generated_tokens[{idx}] must be None or int >= 0"
                    )
                else:
                    gen_tokens.append(int(tok_count))

        raw_latency = parsed.get("latency_s")
        per_item_latency: float
        if (
            raw_latency is not None
            and not isinstance(raw_latency, bool)
            and isinstance(raw_latency, (int, float))
            and math.isfinite(float(raw_latency))
            and float(raw_latency) >= 0.0
        ):
            per_item_latency = float(raw_latency) / float(expected_len)
        else:
            per_item_latency = wall_elapsed / float(expected_len)

        return [
            Stage1Generation(
                raw_text=outputs[idx],
                finish_reason=finish_reasons[idx],
                generated_tokens=gen_tokens[idx],
                latency_s=per_item_latency,
                backend_type="remote_http",
                model_id=self._model_id,
                model_revision=self._model_revision,
                quantization=self._quantization,
                precision_warning=self._precision_warning,
            )
            for idx in range(expected_len)
        ]

    async def generate_stage1_batch(
        self,
        prompts: Sequence[str],
        params: SamplingParams,
    ) -> list[Stage1Generation]:
        """Generate one Stage 1 output per prompt in a single remote HTTP batch call."""
        return await self._post_stage1(prompts, params, req_n_repeats=1)

    async def generate_stage1(self, prompt: str, params: SamplingParams) -> list[str]:
        """Generate ``params.n_repeats`` Stage 1 outputs for ``prompt`` via HTTP POST."""
        generations = await self._post_stage1([prompt], params, req_n_repeats=params.n_repeats)
        return [gen.raw_text for gen in generations]

    async def aclose(self) -> None:
        """Close the underlying ``httpx.AsyncClient`` if owned by this backend."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()


__all__ = [
    "DEFAULT_TIMEOUT",
    "HEALTH_ENDPOINT_PATH",
    "NON_RETRYABLE_STATUS_CODES",
    "RETRYABLE_STATUS_CODES",
    "RemoteHTTPBackend",
    "RemoteHTTPError",
    "STAGE1_ENDPOINT_PATH",
]
