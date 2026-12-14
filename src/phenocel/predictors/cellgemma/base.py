"""Stage 1 inference backend protocol, sampling contract, NullBackend, and factory.

Zero-PyTorch invariant: this module imports ONLY Python standard library
modules, ``phenocel.schemas``, and ``phenocel.predictors.protocol``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol, Self, runtime_checkable

from phenocel.predictors.protocol import PredictorUnavailableError
from phenocel.schemas import BackendType, QuantizationType

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"

ENV_BACKEND: Final[str] = "PHENOCEL_BACKEND"
ENV_REMOTE_URL: Final[str] = "PHENOCEL_REMOTE_URL"
ENV_REMOTE_TOKEN: Final[str] = "PHENOCEL_REMOTE_TOKEN"
ENV_LOCAL_QUANTIZATION: Final[str] = "PHENOCEL_LOCAL_QUANTIZATION"
ENV_LOCAL_MODEL_PATH: Final[str] = "PHENOCEL_LOCAL_MODEL_PATH"
ENV_LOCAL_DEVICE: Final[str] = "PHENOCEL_LOCAL_DEVICE"


class BackendUnavailableError(PredictorUnavailableError):
    """Raised when live Stage 1 inference cannot be served by the active backend."""


@dataclass(frozen=True)
class SamplingParams:
    """Validated Stage 1 sampling parameters with closed Gate 3 empirical defaults."""

    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 64
    max_new_tokens: int = 4096
    n_repeats: int = 5
    seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ValueError(f"temperature must be a finite number (got {self.temperature!r})")
        temp = float(self.temperature)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0 (got {self.temperature!r})")
        object.__setattr__(self, "temperature", temp)

        if isinstance(self.top_p, bool) or not isinstance(self.top_p, (int, float)):
            raise ValueError(f"top_p must be a finite number (got {self.top_p!r})")
        top_p = float(self.top_p)
        if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
            raise ValueError(f"top_p must be finite and in (0, 1] (got {self.top_p!r})")
        object.__setattr__(self, "top_p", top_p)

        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 1:
            raise ValueError(f"top_k must be an integer >= 1 (got {self.top_k!r})")

        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens < 1
        ):
            raise ValueError(
                f"max_new_tokens must be an integer >= 1 (got {self.max_new_tokens!r})"
            )

        if (
            isinstance(self.n_repeats, bool)
            or not isinstance(self.n_repeats, int)
            or self.n_repeats < 1
        ):
            raise ValueError(f"n_repeats must be an integer >= 1 (got {self.n_repeats!r})")

        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0
        ):
            raise ValueError(f"seed must be None or a non-negative integer (got {self.seed!r})")


@dataclass(frozen=True)
class Stage1Generation:
    """Structured Stage 1 generation output with backend provenance metadata."""

    raw_text: str
    finish_reason: str = "eos"
    generated_tokens: int | None = None
    latency_s: float | None = None
    backend_type: BackendType = "null"
    model_id: str = MODEL_ID
    model_revision: str = MODEL_REVISION
    quantization: QuantizationType = "n/a"
    precision_warning: str | None = None


@runtime_checkable
class InferenceBackend(Protocol):
    """Minimal asynchronous Stage 1 generation interface implemented by all adapters."""

    @property
    def backend_type(self) -> BackendType: ...

    @property
    def model_id(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    @property
    def quantization(self) -> QuantizationType: ...

    @property
    def precision_warning(self) -> str | None: ...

    async def generate_stage1(self, prompt: str, params: SamplingParams) -> list[str]: ...

    async def aclose(self) -> None: ...


class NullBackend:
    """Default Zero-GPU backend that permits index searches and rejects live Stage 1."""

    def __init__(
        self,
        *,
        model_id: str = MODEL_ID,
        model_revision: str = MODEL_REVISION,
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not model_revision.strip():
            raise ValueError("model_revision must be a non-empty string")
        self._model_id = model_id.strip()
        self._model_revision = model_revision.strip()

    @property
    def backend_type(self) -> BackendType:
        return "null"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def quantization(self) -> QuantizationType:
        return "n/a"

    @property
    def precision_warning(self) -> str | None:
        return None

    async def generate_stage1(self, prompt: str, params: SamplingParams) -> list[str]:
        """Raise ``BackendUnavailableError`` with actionable Zero-GPU configuration steps."""
        _ = (prompt, params)
        raise BackendUnavailableError(
            "Live Stage 1 simulation is unavailable because PhenoCel is running in Zero-GPU "
            "mode (NullBackend). Precomputed index searches (Modes A/B/C) work fully offline. "
            "To enable live forward simulation, either:\n"
            "  1. Configure PHENOCEL_REMOTE_URL (and PHENOCEL_REMOTE_TOKEN) pointing to a "
            "Modal serverless endpoint deployed via `scripts/serve_modal_endpoint.py`, or\n"
            "  2. Install local GPU dependencies with `pip install \"phenocel[inference-local]\"` "
            "and set `PHENOCEL_BACKEND=local_transformers`."
        )

    async def aclose(self) -> None:
        """No-op cleanup hook for protocol parity."""
        return None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()


def create_backend_from_env(
    backend_type: BackendType | str | None = None,
    *,
    remote_url: str | None = None,
    remote_token: str | None = None,
    quantization: Literal["bf16", "int8", "nf4"] | None = None,
    model_path: str | Path | None = None,
    device: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> InferenceBackend:
    """Resolve and construct an ``InferenceBackend`` using deterministic precedence.

    Precedence:
    1. Explicit ``backend_type`` argument.
    2. ``PHENOCEL_BACKEND`` environment variable (``null`` | ``remote_http`` |
       ``local_transformers``).
    3. ``remote_url`` argument or ``PHENOCEL_REMOTE_URL`` environment variable
       (selects ``RemoteHTTPBackend``).
    4. Default ``NullBackend`` (Zero-GPU First).
    """
    env = os.environ if environ is None else environ

    explicit_backend = backend_type.strip().lower() if isinstance(backend_type, str) else ""
    env_backend = env.get(ENV_BACKEND, "").strip().lower()
    resolved_remote_url = (
        remote_url.strip()
        if remote_url is not None and remote_url.strip()
        else env.get(ENV_REMOTE_URL, "").strip()
    )
    resolved_remote_token: str | None = (
        remote_token
        if remote_token is not None
        else env.get(ENV_REMOTE_TOKEN)
    )

    if explicit_backend:
        selected = explicit_backend
    elif env_backend:
        selected = env_backend
    elif resolved_remote_url:
        selected = "remote_http"
    else:
        selected = "null"

    if selected == "null":
        return NullBackend()

    if selected == "remote_http":
        from phenocel.predictors.cellgemma.remote_http import RemoteHTTPBackend

        return RemoteHTTPBackend(
            base_url=resolved_remote_url or None,
            token=resolved_remote_token,
        )

    if selected == "local_transformers":
        from phenocel.predictors.cellgemma.local_hf import LocalTransformersBackend

        raw_quant = (
            quantization
            if quantization is not None
            else env.get(ENV_LOCAL_QUANTIZATION, "").strip().lower() or "nf4"
        )
        if raw_quant not in ("bf16", "int8", "nf4"):
            raise ValueError(
                f"Unsupported local quantization {raw_quant!r}; expected 'bf16', 'int8', or 'nf4'"
            )
        quant_literal: Literal["bf16", "int8", "nf4"] = (
            "bf16" if raw_quant == "bf16" else ("int8" if raw_quant == "int8" else "nf4")
        )
        resolved_model_path: str | Path | None = (
            model_path
            if model_path is not None
            else (env.get(ENV_LOCAL_MODEL_PATH, "").strip() or None)
        )
        resolved_device = (
            device.strip()
            if device is not None and device.strip()
            else (env.get(ENV_LOCAL_DEVICE, "").strip() or "cuda:0")
        )
        return LocalTransformersBackend(
            model_path=resolved_model_path,
            quantization=quant_literal,
            device=resolved_device,
        )

    raise ValueError(
        f"Unsupported backend_type {selected!r}; "
        "expected 'null', 'remote_http', or 'local_transformers'"
    )


__all__ = [
    "BackendUnavailableError",
    "ENV_BACKEND",
    "ENV_LOCAL_DEVICE",
    "ENV_LOCAL_MODEL_PATH",
    "ENV_LOCAL_QUANTIZATION",
    "ENV_REMOTE_TOKEN",
    "ENV_REMOTE_URL",
    "InferenceBackend",
    "MODEL_ID",
    "MODEL_REVISION",
    "NullBackend",
    "SamplingParams",
    "Stage1Generation",
    "create_backend_from_env",
]
