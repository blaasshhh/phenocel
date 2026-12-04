"""Optional Modal serverless HTTP endpoint for live Stage 1 ``google/cellgemma-e4b`` inference.

Exposes two ASGI routes compatible with ``phenocel.inference.RemoteHTTPBackend``:
- ``GET /health`` — liveness and serving metadata (model ID, revision, precision, engine).
- ``POST /v1/generate_stage1`` — Bearer-authenticated Stage 1 ``+GENE``/``-GENE`` generation
  using the Gate 1 verified ``vllm==0.34.0`` stack on ``NVIDIA L40S`` with weights cached in
  Modal Volume ``phenocel-hf-cache`` (``/cache/hf/cellgemma-e4b``) and ``scaledown_window=60``
  for zero idle cost.

Strict Modal 1.7.0 & Zero-PyTorch hygiene invariants:
- NO ``from __future__ import annotations`` (Modal 1.7.0 ``modal.parameter()`` requires
  evaluated runtime annotations).
- NO ``float`` in ``modal.parameter()`` (only ``int``, ``str``, ``bytes``, ``bool``).
- ZERO unconditional top-level imports of ``modal``, ``torch``, ``transformers``,
  ``vllm``, ``starlette``, or ``fastapi``.
- Stage 2 ``ExpressionDecoder`` ALWAYS executes locally on CPU in pure NumPy; this GPU
  endpoint returns ONLY raw Stage 1 token strings and metadata.

Deployment with fail-closed Bearer authentication:
    modal secret create phenocel-endpoint-auth PHENOCEL_REMOTE_TOKEN=<secret>
    $env:PHENOCEL_MODAL_SECRET_NAME = "phenocel-endpoint-auth"
    modal deploy scripts/serve_modal_endpoint.py
"""

import asyncio
import hmac
import inspect
import json
import math
import os
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

# ---------------------------------------------------------------------------
# Pinned model, serving, and Modal constants (verified Gates 1 & 3)
# ---------------------------------------------------------------------------

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"
SERVING_ENGINE: Final[str] = "vllm==0.34.0"

HF_CACHE_VOLUME_NAME: Final[str] = "phenocel-hf-cache"
HF_CACHE_MOUNT_PATH: Final[str] = "/cache/hf"
MODEL_LOCAL_DIR: Final[str] = "/cache/hf/cellgemma-e4b"

DEFAULT_GPU: Final[str] = "L40S"
MAX_MODEL_LEN: Final[int] = 12288
DEFAULT_MAX_NEW_TOKENS: Final[int] = 4096
MAX_ALLOWED_NEW_TOKENS: Final[int] = 8192
DEFAULT_TEMPERATURE: Final[float] = 0.7
DEFAULT_TOP_P: Final[float] = 0.95
DEFAULT_TOP_K: Final[int] = 64

MAX_PROMPTS_PER_REQUEST: Final[int] = 32
MAX_REPEATS_PER_PROMPT: Final[int] = 10
MAX_TOTAL_GENERATIONS_PER_REQUEST: Final[int] = 64

ENV_ENDPOINT_TOKEN: Final[str] = "PHENOCEL_REMOTE_TOKEN"
ENV_ALLOW_UNAUTHENTICATED: Final[str] = "PHENOCEL_ALLOW_UNAUTHENTICATED"
ENV_MODAL_SECRET_NAME: Final[str] = "PHENOCEL_MODAL_SECRET_NAME"

GEMMA4_TURN_PREFIX: Final[str] = "<bos><|turn>user\n"
GEMMA4_TURN_SUFFIX: Final[str] = "<turn|>\n<|turn>model\n"
_FORBIDDEN_BODY_TOKENS: Final[tuple[str, ...]] = (
    "<|think|>",
    "<bos>",
    "<|turn>",
    "<turn|>",
)


# ---------------------------------------------------------------------------
# Container-safe pure-Python helpers (zero modal/torch/starlette at top level)
# ---------------------------------------------------------------------------


def sanitize_json_payload(payload: Any) -> Any:
    """Round-trip payloads through strict JSON to strip non-primitive types and reject NaN/Inf."""
    return json.loads(json.dumps(payload, allow_nan=False))


def _reject_non_finite_constant(constant: str) -> Any:
    raise ValueError(f"JSON body contains forbidden non-finite constant: {constant!r}")


def _strict_json_loads(raw_text: str) -> Any:
    try:
        return json.loads(raw_text, parse_constant=_reject_non_finite_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON request body: {exc}") from exc


def validate_gemma4_turn_prompt(prompt: str) -> str:
    """Enforce the exact non-conversational ``google/cellgemma-e4b`` Gemma 4 turn contract."""
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Prompt must be a non-empty string")
    if "<|think|>" in prompt:
        raise ValueError(
            "Forbidden reasoning token '<|think|>' is not allowed in CellGemma prompts"
        )
    if not prompt.startswith(GEMMA4_TURN_PREFIX) or not prompt.endswith(GEMMA4_TURN_SUFFIX):
        raise ValueError(
            "Prompt must strictly follow the non-conversational Gemma 4 turn template "
            "'<bos><|turn>user\\n{body}<turn|>\\n<|turn>model\\n'"
        )
    body = prompt[len(GEMMA4_TURN_PREFIX) : len(prompt) - len(GEMMA4_TURN_SUFFIX)]
    if not body.strip():
        raise ValueError("Prompt body inside Gemma 4 turn wrapper must not be empty")
    for forbidden in _FORBIDDEN_BODY_TOKENS:
        if forbidden in body:
            raise ValueError(
                f"Prompt body contains forbidden nested control token {forbidden!r}"
            )
    return prompt


def validate_stage1_request(payload: Any) -> dict[str, Any]:
    """Validate and normalize a ``POST /v1/generate_stage1`` JSON payload."""
    if not isinstance(payload, Mapping):
        raise ValueError("Request payload must be a JSON object")

    has_prompts = "prompts" in payload and payload["prompts"] is not None
    has_prompt = "prompt" in payload and payload["prompt"] is not None
    if has_prompts and has_prompt:
        raise ValueError("Provide either 'prompts' or 'prompt', not both")
    if not has_prompts and not has_prompt:
        raise ValueError("Request must include non-empty 'prompts' list (or 'prompt' string)")

    raw_prompts: list[str]
    if has_prompts:
        candidate = payload["prompts"]
        if not isinstance(candidate, list) or not candidate:
            raise ValueError("'prompts' must be a non-empty JSON list of strings")
        raw_prompts = candidate
    else:
        single = payload["prompt"]
        if not isinstance(single, str):
            raise ValueError("'prompt' must be a string")
        raw_prompts = [single]

    if len(raw_prompts) > MAX_PROMPTS_PER_REQUEST:
        raise ValueError(
            f"Too many prompts ({len(raw_prompts)}); maximum per request is "
            f"{MAX_PROMPTS_PER_REQUEST}"
        )

    validated_prompts = [validate_gemma4_turn_prompt(p) for p in raw_prompts]

    raw_temp = payload.get("temperature", DEFAULT_TEMPERATURE)
    if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
        raise ValueError(f"temperature must be a finite number (got {raw_temp!r})")
    temperature = float(raw_temp)
    if not math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0 (got {raw_temp!r})")

    raw_top_p = payload.get("top_p", DEFAULT_TOP_P)
    if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
        raise ValueError(f"top_p must be a finite number (got {raw_top_p!r})")
    top_p = float(raw_top_p)
    if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
        raise ValueError(f"top_p must be finite and in (0, 1] (got {raw_top_p!r})")

    raw_top_k = payload.get("top_k", DEFAULT_TOP_K)
    if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1 (got {raw_top_k!r})")

    raw_max_tokens = payload.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
    if (
        isinstance(raw_max_tokens, bool)
        or not isinstance(raw_max_tokens, int)
        or raw_max_tokens < 1
        or raw_max_tokens > MAX_ALLOWED_NEW_TOKENS
    ):
        raise ValueError(
            f"max_new_tokens must be an integer in [1, {MAX_ALLOWED_NEW_TOKENS}] "
            f"(got {raw_max_tokens!r})"
        )

    raw_repeats = payload.get("n_repeats", 1)
    if (
        isinstance(raw_repeats, bool)
        or not isinstance(raw_repeats, int)
        or raw_repeats < 1
        or raw_repeats > MAX_REPEATS_PER_PROMPT
    ):
        raise ValueError(
            f"n_repeats must be an integer in [1, {MAX_REPEATS_PER_PROMPT}] "
            f"(got {raw_repeats!r})"
        )

    total_gens = len(validated_prompts) * raw_repeats
    if total_gens > MAX_TOTAL_GENERATIONS_PER_REQUEST:
        raise ValueError(
            f"len(prompts) * n_repeats = {total_gens} exceeds maximum "
            f"{MAX_TOTAL_GENERATIONS_PER_REQUEST}"
        )

    raw_seed = payload.get("seed", None)
    seed: int | None
    if raw_seed is None:
        seed = None
    elif isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
        raise ValueError(f"seed must be null or a non-negative integer (got {raw_seed!r})")
    else:
        seed = int(raw_seed)

    return {
        "prompts": validated_prompts,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": int(raw_top_k),
        "max_new_tokens": int(raw_max_tokens),
        "n_repeats": int(raw_repeats),
        "seed": seed,
    }


def verify_bearer_token(
    authorization_header: str | None,
    expected_token: str | None,
    *,
    allow_unauthenticated: bool = False,
) -> tuple[bool, int, str]:
    """Verify HTTP Bearer token with constant-time ``hmac.compare_digest`` (fail-closed)."""
    cleaned_expected = expected_token.strip() if isinstance(expected_token, str) else ""
    if not cleaned_expected:
        if allow_unauthenticated:
            return True, 200, ""
        return (
            False,
            503,
            "Endpoint authentication token is not configured on the server (fail-closed).",
        )

    if not isinstance(authorization_header, str):
        return False, 401, "Unauthorized: missing Authorization Bearer token."

    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False, 401, "Unauthorized: expected 'Authorization: Bearer <token>'."

    provided_token = parts[1].strip()
    if not provided_token or not hmac.compare_digest(
        provided_token.encode("utf-8"),
        cleaned_expected.encode("utf-8"),
    ):
        return False, 401, "Unauthorized: invalid Bearer token."

    return True, 200, ""


def validate_pretokenized_ids(
    input_ids: Sequence[int],
    bos_token_id: int | None,
    *,
    max_new_tokens: int,
    max_model_len: int = MAX_MODEL_LEN,
) -> list[int]:
    """Enforce single ``<bos>`` and ``len(ids) + max_new_tokens <= max_model_len``."""
    ids = [int(tok) for tok in input_ids]
    if len(ids) < 2:
        raise ValueError(f"Pre-tokenized prompt must have at least 2 tokens (got {len(ids)})")
    if bos_token_id is not None:
        if ids[0] != bos_token_id:
            raise ValueError(
                f"Pre-tokenized prompt must start with bos_token_id={bos_token_id} (got {ids[0]})"
            )
        if ids[1] == bos_token_id:
            raise ValueError(
                f"Double <bos> detected in pre-tokenized prompt: [{ids[0]}, {ids[1]}]"
            )
    if len(ids) + int(max_new_tokens) > int(max_model_len):
        raise ValueError(
            f"Prompt ({len(ids)} tokens) + max_new_tokens ({max_new_tokens}) "
            f"exceeds max_model_len ({max_model_len})"
        )
    return ids


def _normalize_finish_reason(raw_reason: Any) -> str:
    if isinstance(raw_reason, Mapping):
        raw_reason = raw_reason.get("type", "unknown")
    val = str(raw_reason or "unknown").lower()
    if val in {"stop", "eos", "eot", "eos_or_eot", "matched"}:
        return "eos_or_eot"
    if val in {"length", "max_tokens", "max_new_tokens"}:
        return "length"
    return val


def _query_gpu_name_no_cuda_init() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        first = next((line.strip() for line in out.splitlines() if line.strip()), "")
        return first or "unknown-gpu"
    except Exception:
        return "unknown-gpu"


def build_asgi_app(
    generate_fn: Callable[[dict[str, Any]], Any],
    *,
    expected_token: str | None = None,
    allow_unauthenticated: bool = False,
    health_metadata: Mapping[str, Any] | None = None,
) -> Any:
    """Build a CPU-testable Starlette ASGI app for ``GET /health`` and ``POST /v1/generate_stage1``.

    Lazily imports ``starlette`` inside this function so module import remains zero-dependency.
    """
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    base_health: dict[str, Any] = {
        "status": "ok",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantization": "bf16",
        "precision_warning": None,
        "serving_engine": SERVING_ENGINE,
        "auth_configured": bool(isinstance(expected_token, str) and expected_token.strip()),
    }
    if health_metadata:
        for key, val in health_metadata.items():
            base_health[str(key)] = val

    sync_generate_lock = asyncio.Lock()

    async def health_handler(_request: Request) -> JSONResponse:
        return JSONResponse(sanitize_json_payload(base_health), status_code=200)

    async def generate_stage1_handler(request: Request) -> JSONResponse:
        ok, status_code, err_msg = verify_bearer_token(
            request.headers.get("authorization"),
            expected_token,
            allow_unauthenticated=allow_unauthenticated,
        )
        if not ok:
            return JSONResponse(
                sanitize_json_payload({"error": err_msg}),
                status_code=status_code,
            )

        try:
            raw_bytes = await request.body()
            raw_body = _strict_json_loads(raw_bytes.decode("utf-8"))
            validated_req = validate_stage1_request(raw_body)
        except (UnicodeDecodeError, ValueError) as exc:
            return JSONResponse(
                sanitize_json_payload({"error": str(exc)}),
                status_code=400,
            )

        try:
            if inspect.iscoroutinefunction(generate_fn):
                result = await generate_fn(validated_req)
            else:
                async with sync_generate_lock:
                    result = await asyncio.to_thread(generate_fn, validated_req)
                if inspect.isawaitable(result):
                    result = await result
        except ValueError as exc:
            return JSONResponse(
                sanitize_json_payload({"error": str(exc)}),
                status_code=400,
            )
        except Exception as exc:
            return JSONResponse(
                sanitize_json_payload({"error": f"Stage 1 inference error: {type(exc).__name__}"}),
                status_code=500,
            )

        try:
            clean_payload = sanitize_json_payload(result)
        except (TypeError, ValueError) as exc:
            return JSONResponse(
                sanitize_json_payload({"error": f"Invalid generator payload: {exc}"}),
                status_code=500,
            )
        return JSONResponse(clean_payload, status_code=200)

    return Starlette(
        routes=[
            Route("/health", health_handler, methods=["GET"]),
            Route("/v1/generate_stage1", generate_stage1_handler, methods=["POST"]),
        ]
    )


# ---------------------------------------------------------------------------
# Modal serverless deployment block (strictly guarded; never imported on CPU)
# ---------------------------------------------------------------------------

try:
    import modal as _modal
except ImportError:
    _modal = None

modal: Any = _modal

if modal is not None:
    _HF_CONTAINER_ENV: dict[str, str] = {
        "HF_HOME": HF_CACHE_MOUNT_PATH,
        "HF_HUB_CACHE": f"{HF_CACHE_MOUNT_PATH}/hub",
        "HF_XET_CACHE": f"{HF_CACHE_MOUNT_PATH}/xet",
    }

    hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    app = modal.App("phenocel-live-endpoint")

    # Verified Gate 1 / S2B vLLM stack + ASGI server dependencies.
    vllm_endpoint_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm==0.34.0",
            "transformers==5.22.2",
            "huggingface-hub==2.5.0",
            "starlette",
            "uvicorn",
        )
        .env(_HF_CONTAINER_ENV)
    )

    _modal_secret_name = os.environ.get(ENV_MODAL_SECRET_NAME, "").strip()
    _endpoint_secrets = (
        [modal.Secret.from_name(_modal_secret_name)] if _modal_secret_name else []
    )

    @app.cls(
        image=vllm_endpoint_image,
        gpu=DEFAULT_GPU,
        scaledown_window=60,
        timeout=600,
        startup_timeout=900,
        retries=modal.Retries(max_retries=0),
        volumes={HF_CACHE_MOUNT_PATH: hf_cache_vol},
        secrets=_endpoint_secrets,
    )
    class CellGemmaEndpoint:
        """Warm-container Modal ASGI endpoint serving ``google/cellgemma-e4b`` Stage 1.

        Modal 1.7.0 rule: ``modal.parameter()`` ONLY uses ``int, str, bytes, bool`` (no float).
        """

        max_model_len: int = modal.parameter(default=MAX_MODEL_LEN)
        max_num_seqs: int = modal.parameter(default=64)
        gpu_memory_utilization_str: str = modal.parameter(default="0.92")
        enable_prefix_caching: int = modal.parameter(default=1)

        @modal.enter()
        def load_model(self) -> None:
            import torch
            import transformers
            import vllm
            from transformers import AutoTokenizer
            from vllm import LLM

            model_dir = Path(MODEL_LOCAL_DIR)
            if not (model_dir / "config.json").exists():
                raise RuntimeError(
                    f"Model weights not found at {MODEL_LOCAL_DIR}. "
                    "Populate Modal Volume 'phenocel-hf-cache' first."
                )

            self.gpu_name = _query_gpu_name_no_cuda_init()
            self.gpu_memory_utilization = float(self.gpu_memory_utilization_str)
            self.prefix_caching_enabled = bool(self.enable_prefix_caching)
            self.package_versions = {
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "vllm": str(vllm.__version__),
            }

            self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            self.bos_token_id = self.tokenizer.bos_token_id
            eos_id = self.tokenizer.eos_token_id
            eot_id = self.tokenizer.convert_tokens_to_ids("<turn|>")
            stop_ids: list[int] = []
            for cand in (eos_id, eot_id):
                if (
                    cand is not None
                    and not isinstance(cand, bool)
                    and isinstance(cand, int)
                    and cand >= 0
                    and cand not in stop_ids
                ):
                    stop_ids.append(int(cand))
            if not stop_ids:
                raise RuntimeError("Failed to resolve eos_token_id / <turn|> stop token IDs")
            self.stop_token_ids = stop_ids

            self.enforce_eager_used = False
            self.cuda_graph_fallback_reason: str | None = None
            llm_kwargs: dict[str, Any] = {
                "model": str(model_dir),
                "dtype": "bfloat16",
                "trust_remote_code": False,
                "max_model_len": int(self.max_model_len),
                "max_num_seqs": int(self.max_num_seqs),
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "enable_prefix_caching": self.prefix_caching_enabled,
            }

            t0 = time.perf_counter()
            try:
                self.llm = LLM(enforce_eager=False, **llm_kwargs)
            except Exception as graph_exc:
                self.cuda_graph_fallback_reason = f"{type(graph_exc).__name__}: {graph_exc}"
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
                self.enforce_eager_used = True
                t0 = time.perf_counter()
                self.llm = LLM(enforce_eager=True, **llm_kwargs)

            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            self.model_load_time_s = float(time.perf_counter() - t0)

        def _generate_stage1_vllm(self, req: dict[str, Any]) -> dict[str, Any]:
            import torch
            from vllm import SamplingParams as VLLMSamplingParams

            prompts: list[str] = req["prompts"]
            n_repeats: int = int(req["n_repeats"])
            max_new_tokens: int = int(req["max_new_tokens"])
            temperature: float = float(req["temperature"])
            top_p: float = float(req["top_p"])
            top_k: int = int(req["top_k"])
            base_seed: int | None = req["seed"]

            vllm_inputs: list[dict[str, list[int]]] = []
            sampling_list: list[Any] = []
            for p_idx, prompt in enumerate(prompts):
                encoded = self.tokenizer(prompt, add_special_tokens=False)
                raw_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
                valid_ids = validate_pretokenized_ids(
                    raw_ids,
                    self.bos_token_id,
                    max_new_tokens=max_new_tokens,
                    max_model_len=int(self.max_model_len),
                )
                for rep_idx in range(n_repeats):
                    vllm_inputs.append({"prompt_token_ids": list(valid_ids)})
                    sp_kwargs: dict[str, Any] = {
                        "temperature": temperature,
                        "top_p": top_p if temperature > 0.0 else 1.0,
                        "top_k": top_k if temperature > 0.0 else -1,
                        "max_tokens": max_new_tokens,
                        "stop_token_ids": list(self.stop_token_ids),
                        "skip_special_tokens": True,
                    }
                    if base_seed is not None:
                        sp_kwargs["seed"] = int(base_seed) + p_idx * n_repeats + rep_idx
                    sampling_list.append(VLLMSamplingParams(**sp_kwargs))

            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            req_outputs = self.llm.generate(vllm_inputs, sampling_list)
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            latency_s = float(time.perf_counter() - t0)

            outputs: list[str] = []
            finish_reasons: list[str] = []
            generated_tokens: list[int] = []
            for req_out in req_outputs:
                out0 = req_out.outputs[0]
                outputs.append(str(out0.text or "").strip())
                finish_reasons.append(_normalize_finish_reason(out0.finish_reason))
                generated_tokens.append(int(len(out0.token_ids)))

            return {
                "outputs": outputs,
                "finish_reasons": finish_reasons,
                "generated_tokens": generated_tokens,
                "latency_s": latency_s,
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "quantization": "bf16",
                "precision_warning": None,
                "serving_engine": SERVING_ENGINE,
            }

        @modal.asgi_app()
        def asgi_app(self) -> Any:
            expected_token = os.environ.get(ENV_ENDPOINT_TOKEN)
            allow_unauth = os.environ.get(ENV_ALLOW_UNAUTHENTICATED, "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            return build_asgi_app(
                self._generate_stage1_vllm,
                expected_token=expected_token,
                allow_unauthenticated=allow_unauth,
                health_metadata={
                    "gpu_name": str(self.gpu_name),
                    "enforce_eager": bool(self.enforce_eager_used),
                    "model_load_time_s": float(self.model_load_time_s),
                    "max_model_len": int(self.max_model_len),
                    "package_versions": self.package_versions,
                },
            )


__all__ = [
    "DEFAULT_GPU",
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_P",
    "ENV_ALLOW_UNAUTHENTICATED",
    "ENV_ENDPOINT_TOKEN",
    "ENV_MODAL_SECRET_NAME",
    "GEMMA4_TURN_PREFIX",
    "GEMMA4_TURN_SUFFIX",
    "HF_CACHE_MOUNT_PATH",
    "HF_CACHE_VOLUME_NAME",
    "MAX_ALLOWED_NEW_TOKENS",
    "MAX_MODEL_LEN",
    "MAX_PROMPTS_PER_REQUEST",
    "MAX_REPEATS_PER_PROMPT",
    "MAX_TOTAL_GENERATIONS_PER_REQUEST",
    "MODEL_ID",
    "MODEL_LOCAL_DIR",
    "MODEL_REVISION",
    "SERVING_ENGINE",
    "build_asgi_app",
    "sanitize_json_payload",
    "validate_gemma4_turn_prompt",
    "validate_pretokenized_ids",
    "validate_stage1_request",
    "verify_bearer_token",
]
