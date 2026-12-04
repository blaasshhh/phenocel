"""Unit tests for Stage 1 backends (Null, RemoteHTTP, LocalTransformers) — 100% Zero-GPU."""

from __future__ import annotations

import importlib
import math
import sys
import types
from typing import Any

import httpx
import pytest
import respx

from phenocel.inference.backends import (
    ATTN_LINEAR_NAMES,
    BNB_SKIP_MODULES,
    MLP_LINEAR_NAMES,
    MODEL_ID,
    MODEL_REVISION,
    PLE_LINEAR_NAMES,
    BackendUnavailableError,
    InferenceBackend,
    LocalTransformersBackend,
    NullBackend,
    RemoteHTTPBackend,
    RemoteHTTPError,
    SamplingParams,
    audit_quantized_model,
    build_bnb_config_kwargs,
    build_left_padded_batch,
    build_precision_warning,
    create_backend_from_env,
    trim_generated_token_ids,
    validate_pretokenized_prompt,
)

SAMPLE_PROMPT = "<bos><|turn>user\nTarget: <turn|>\n<|turn>model\n"


# ---------------------------------------------------------------------------
# SamplingParams, NullBackend, and factory tests
# ---------------------------------------------------------------------------


def test_sampling_params_gate3_defaults_and_strict_validation() -> None:
    sp = SamplingParams()
    assert sp.temperature == 0.7
    assert sp.top_p == 0.95
    assert sp.top_k == 64
    assert sp.max_new_tokens == 4096
    assert sp.n_repeats == 5
    assert sp.seed is None

    for bad in (
        {"temperature": True},
        {"temperature": math.nan},
        {"temperature": math.inf},
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"top_p": False},
        {"top_k": 0},
        {"top_k": True},
        {"max_new_tokens": 0},
        {"n_repeats": 0},
        {"seed": -1},
        {"seed": True},
    ):
        with pytest.raises(ValueError):
            SamplingParams(**bad)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_null_backend_contract_and_actionable_error() -> None:
    backend = NullBackend()
    assert isinstance(backend, InferenceBackend)
    assert backend.backend_type == "null"
    assert backend.model_id == MODEL_ID
    assert backend.model_revision == MODEL_REVISION
    assert backend.quantization == "n/a"
    assert backend.precision_warning is None

    with pytest.raises(BackendUnavailableError) as exc_info:
        await backend.generate_stage1(SAMPLE_PROMPT, SamplingParams(n_repeats=1))
    msg = str(exc_info.value)
    assert "PHENOCEL_REMOTE_URL" in msg
    assert "scripts/serve_modal_endpoint.py" in msg
    assert 'phenocel[inference-local]' in msg
    await backend.aclose()


def test_create_backend_from_env_precedence() -> None:
    # Default -> NullBackend
    b_default = create_backend_from_env(environ={})
    assert isinstance(b_default, NullBackend)

    # PHENOCEL_REMOTE_URL alone -> RemoteHTTPBackend
    b_url = create_backend_from_env(
        environ={"PHENOCEL_REMOTE_URL": "https://modal.example.com", "PHENOCEL_REMOTE_TOKEN": "tok"}
    )
    assert isinstance(b_url, RemoteHTTPBackend)
    assert b_url.generate_url == "https://modal.example.com/v1/generate_stage1"

    # PHENOCEL_BACKEND overrides PHENOCEL_REMOTE_URL
    b_env_null = create_backend_from_env(
        environ={"PHENOCEL_BACKEND": "null", "PHENOCEL_REMOTE_URL": "https://modal.example.com"}
    )
    assert isinstance(b_env_null, NullBackend)

    # Explicit backend_type overrides PHENOCEL_BACKEND
    b_explicit_local = create_backend_from_env(
        "local_transformers",
        environ={"PHENOCEL_BACKEND": "null", "PHENOCEL_LOCAL_QUANTIZATION": "int8"},
    )
    assert isinstance(b_explicit_local, LocalTransformersBackend)
    assert b_explicit_local.quantization == "int8"
    assert not b_explicit_local.is_loaded

    with pytest.raises(ValueError, match="Unsupported backend_type"):
        create_backend_from_env("bogus_backend", environ={})


# ---------------------------------------------------------------------------
# RemoteHTTPBackend tests (respx mocks, retries, redaction, strict JSON)
# ---------------------------------------------------------------------------


def test_remote_http_url_validation_and_resolution() -> None:
    b_root = RemoteHTTPBackend(base_url="https://api.modal.test/")
    assert b_root.generate_url == "https://api.modal.test/v1/generate_stage1"
    assert b_root.health_url == "https://api.modal.test/health"

    b_full = RemoteHTTPBackend(base_url="http://localhost:8000/prefix/v1/generate_stage1")
    assert b_full.generate_url == "http://localhost:8000/prefix/v1/generate_stage1"
    assert b_full.health_url == "http://localhost:8000/prefix/health"

    for bad_url in ("", "   ", "ftp://example.com", "https://", "https://a.com?x=1"):
        with pytest.raises(ValueError):
            RemoteHTTPBackend(base_url=bad_url)


@pytest.mark.asyncio
async def test_remote_http_success_batch_health_and_token_privacy() -> None:
    secret_token = "super-secret-bearer-token-999"
    with respx.mock(assert_all_called=True) as router:
        health_route = router.get("https://modal.test/health").mock(
            return_value=httpx.Response(
                200,
                json={
                    "status": "ok",
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "quantization": "bf16",
                    "precision_warning": None,
                },
            )
        )
        gen_route = router.post("https://modal.test/v1/generate_stage1").mock(
            side_effect=[
                httpx.Response(
                    200,
                    json={
                        "outputs": ["+MYC -EGFR", "+TP53 -BIRC5"],
                        "finish_reasons": ["eos_or_eot", "eos_or_eot"],
                        "generated_tokens": [4, 4],
                        "latency_s": 0.4,
                        "model_revision": MODEL_REVISION,
                        "quantization": "bf16",
                    },
                ),
                httpx.Response(
                    200,
                    json={
                        "outputs": ["+CDKN1A", "-MKI67"],
                        "finish_reasons": ["eos_or_eot", "length"],
                        "generated_tokens": [2, 10],
                        "latency_s": 0.6,
                    },
                ),
            ]
        )

        async with RemoteHTTPBackend(
            base_url="https://modal.test",
            token=secret_token,
        ) as backend:
            assert secret_token not in repr(backend)
            health = await backend.healthcheck()
            assert health["status"] == "ok"

            outs = await backend.generate_stage1(SAMPLE_PROMPT, SamplingParams(n_repeats=2))
            assert outs == ["+MYC -EGFR", "+TP53 -BIRC5"]

            batch = await backend.generate_stage1_batch(
                [SAMPLE_PROMPT, SAMPLE_PROMPT],
                SamplingParams(n_repeats=5, seed=7),
            )
            assert [g.raw_text for g in batch] == ["+CDKN1A", "-MKI67"]
            assert [g.finish_reason for g in batch] == ["eos_or_eot", "length"]
            assert [g.generated_tokens for g in batch] == [2, 10]
            assert all(g.backend_type == "remote_http" for g in batch)

        assert health_route.calls[0].request.headers["Authorization"] == f"Bearer {secret_token}"
        req0_body = gen_route.calls[0].request.read().decode("utf-8")
        assert '"n_repeats":2' in req0_body or '"n_repeats": 2' in req0_body
        req1_body = gen_route.calls[1].request.read().decode("utf-8")
        assert '"n_repeats":1' in req1_body or '"n_repeats": 1' in req1_body


@pytest.mark.asyncio
async def test_remote_http_retries_transient_errors_and_respects_retry_after() -> None:
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://modal.test/v1/generate_stage1").mock(
            side_effect=[
                httpx.ReadTimeout("cold start timeout"),
                httpx.Response(429, headers={"Retry-After": "3.5"}, text="rate limited"),
                httpx.Response(503, text="starting"),
                httpx.Response(200, json={"outputs": ["+MYC"]}),
            ]
        )
        async with RemoteHTTPBackend(
            base_url="https://modal.test",
            max_retries=3,
            base_delay_s=1.0,
            max_delay_s=10.0,
            sleep_fn=_fake_sleep,
        ) as backend:
            out = await backend.generate_stage1(SAMPLE_PROMPT, SamplingParams(n_repeats=1))
            assert out == ["+MYC"]

        assert len(route.calls) == 4
        assert sleeps == [1.0, 3.5, 4.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
async def test_remote_http_fails_immediately_on_non_retryable_status_without_token_leak(
    status_code: int,
) -> None:
    secret_token = "never-leak-this-token"
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with respx.mock(assert_all_called=True) as router:
        route = router.post("https://modal.test/v1/generate_stage1").mock(
            return_value=httpx.Response(status_code, text=f"bad request echoing {secret_token}")
        )
        async with RemoteHTTPBackend(
            base_url="https://modal.test",
            token=secret_token,
            max_retries=3,
            sleep_fn=_fake_sleep,
        ) as backend:
            with pytest.raises(RemoteHTTPError) as exc_info:
                await backend.generate_stage1(SAMPLE_PROMPT, SamplingParams(n_repeats=1))

        assert exc_info.value.status_code == status_code
        assert secret_token not in str(exc_info.value)
        assert "[REDACTED]" in str(exc_info.value)
        assert len(route.calls) == 1
        assert sleeps == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_body",
    [
        '{"outputs": ["+MYC"], "latency_s": NaN}',
        '{"outputs": ["+MYC"], "latency_s": Infinity}',
        '{"outputs": ["+MYC", "+TP53"]}',  # wrong length for n_repeats=1
        '{"outputs": [123]}',
        "not json at all",
    ],
)
async def test_remote_http_rejects_malformed_or_non_finite_json(raw_body: str) -> None:
    with respx.mock(assert_all_called=True) as router:
        router.post("https://modal.test/v1/generate_stage1").mock(
            return_value=httpx.Response(200, text=raw_body)
        )
        async with RemoteHTTPBackend(base_url="https://modal.test", max_retries=0) as backend:
            with pytest.raises(ValueError):
                await backend.generate_stage1(SAMPLE_PROMPT, SamplingParams(n_repeats=1))


# ---------------------------------------------------------------------------
# LocalTransformersBackend pure helpers & CPU-stubbed quantization audit
# ---------------------------------------------------------------------------


def test_local_hf_bnb_config_and_precision_warnings() -> None:
    assert "lm_head" in BNB_SKIP_MODULES
    assert "embed_tokens" in BNB_SKIP_MODULES
    assert "embed_tokens_per_layer" in BNB_SKIP_MODULES
    for ple_name in PLE_LINEAR_NAMES:
        assert ple_name in BNB_SKIP_MODULES

    assert build_bnb_config_kwargs("bf16") is None

    int8_cfg = build_bnb_config_kwargs("int8")
    assert int8_cfg == {
        "load_in_8bit": True,
        "llm_int8_threshold": 6.0,
        "llm_int8_skip_modules": list(BNB_SKIP_MODULES),
    }

    nf4_cfg = build_bnb_config_kwargs("nf4")
    assert nf4_cfg == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "bfloat16",
        "llm_int8_skip_modules": list(BNB_SKIP_MODULES),
    }

    assert build_precision_warning("bf16") is None
    assert build_precision_warning("n/a") is None

    nf4_warn = build_precision_warning("nf4")
    assert nf4_warn is not None
    for needle in ("99.4%", "93.7%", "71.2%", "81.6%", "ABL1", "0.254", "0.848", "bfloat16"):
        assert needle in nf4_warn

    nf4_crispr = build_precision_warning("nf4", modality="crispr_knockdown")
    assert nf4_crispr is not None and "CRISPRi" in nf4_crispr

    int8_warn = build_precision_warning("int8")
    assert int8_warn is not None
    for needle in ("99.5%", "99.8%", "81.6%", "2.88x", "bfloat16"):
        assert needle in int8_warn


def test_local_hf_token_helpers() -> None:
    assert validate_pretokenized_prompt([2, 10, 20], bos_token_id=2) == [2, 10, 20]
    with pytest.raises(ValueError, match="non-empty"):
        validate_pretokenized_prompt([], bos_token_id=2)
    with pytest.raises(ValueError, match="start with bos_token_id"):
        validate_pretokenized_prompt([10, 20], bos_token_id=2)
    with pytest.raises(ValueError, match="Double <bos>"):
        validate_pretokenized_prompt([2, 2, 20], bos_token_id=2)

    padded, mask = build_left_padded_batch([[2, 10], [2, 11, 12, 13]], pad_token_id=0)
    assert padded == [[0, 0, 2, 10], [2, 11, 12, 13]]
    assert mask == [[0, 0, 1, 1], [1, 1, 1, 1]]

    trimmed, count, reason = trim_generated_token_ids(
        [5, 6, 1, 0, 0], stop_token_ids={1, 106}, pad_token_id=0, max_new_tokens=10
    )
    assert (trimmed, count, reason) == ([5, 6], 3, "eos_or_eot")

    trimmed_len, count_len, reason_len = trim_generated_token_ids(
        [5, 6, 7, 8], stop_token_ids={1}, pad_token_id=0, max_new_tokens=4
    )
    assert (trimmed_len, count_len, reason_len) == ([5, 6, 7, 8], 4, "length")


def _build_stub_ml_libs() -> tuple[Any, Any]:
    """Create lightweight CPU-only ``torch`` & ``bitsandbytes`` stubs for Gate 5 audit tests."""

    class _Device:
        def __init__(self, spec: str) -> None:
            if ":" in spec:
                t, idx = spec.split(":", 1)
                self.type = t
                self.index = int(idx)
            else:
                self.type = spec
                self.index = None

        def __str__(self) -> str:
            return f"{self.type}:{self.index}" if self.index is not None else self.type

    class _Param:
        def __init__(
            self,
            dtype: str,
            device: str = "cuda:0",
            ptr: int = 1000,
            quant_type: str | None = None,
        ) -> None:
            self.dtype = dtype
            self.device = _Device(device)
            self._ptr = ptr
            self.quant_type = quant_type

        def data_ptr(self) -> int:
            return self._ptr

    class _Linear:
        def __init__(
            self,
            dtype: str = "torch.bfloat16",
            device: str = "cuda:0",
            ptr: int = 1000,
            quant_type: str | None = None,
        ) -> None:
            self.weight = _Param(dtype=dtype, device=device, ptr=ptr, quant_type=quant_type)

    class _Embedding:
        def __init__(
            self, dtype: str = "torch.bfloat16", device: str = "cuda:0", ptr: int = 1000
        ) -> None:
            self.weight = _Param(dtype=dtype, device=device, ptr=ptr)

    class Linear8bitLt(_Linear):
        pass

    class Linear4bit(_Linear):
        pass

    torch_stub = types.SimpleNamespace(
        bfloat16="torch.bfloat16",
        float16="torch.float16",
        long="torch.int64",
        nn=types.SimpleNamespace(Linear=_Linear, Embedding=_Embedding),
    )
    bnb_stub = types.SimpleNamespace(
        nn=types.SimpleNamespace(Linear8bitLt=Linear8bitLt, Linear4bit=Linear4bit)
    )
    return torch_stub, bnb_stub


def _build_stub_gemma4(
    torch_stub: Any,
    bnb_stub: Any,
    quant_mode: str,
    *,
    num_layers: int = 2,
    device: str = "cuda:0",
    tie_lm_head: bool = True,
    quantize_lm_head: bool = False,
    quantize_ple: bool = False,
    nf4_quant_type: str = "nf4",
) -> Any:
    linear_cls = torch_stub.nn.Linear
    embed_cls = torch_stub.nn.Embedding
    embed_ptr = 777777

    embed_tokens = embed_cls(dtype=torch_stub.bfloat16, device=device, ptr=embed_ptr)
    embed_ple = embed_cls(dtype=torch_stub.bfloat16, device=device, ptr=888888)
    ple_proj_cls = bnb_stub.nn.Linear4bit if quantize_ple else linear_cls
    ple_model_proj = ple_proj_cls(dtype=torch_stub.bfloat16, device=device, ptr=100)

    lm_head_cls = bnb_stub.nn.Linear4bit if quantize_lm_head else linear_cls
    lm_head = lm_head_cls(
        dtype=torch_stub.bfloat16,
        device=device,
        ptr=embed_ptr if tie_lm_head else 999999,
    )

    modules: list[tuple[str, Any]] = [
        ("model.embed_tokens", embed_tokens),
        ("model.embed_tokens_per_layer", embed_ple),
        ("model.per_layer_model_projection", ple_model_proj),
        ("lm_head", lm_head),
    ]
    params: list[tuple[str, Any]] = [
        ("model.embed_tokens.weight", embed_tokens.weight),
        ("model.embed_tokens_per_layer.weight", embed_ple.weight),
        ("model.per_layer_model_projection.weight", ple_model_proj.weight),
        ("lm_head.weight", lm_head.weight),
    ]

    for layer_idx in range(num_layers):
        for ple_name in ("per_layer_input_gate", "per_layer_projection"):
            mod = linear_cls(dtype=torch_stub.bfloat16, device=device, ptr=200 + layer_idx)
            full = f"model.layers.{layer_idx}.{ple_name}"
            modules.append((full, mod))
            params.append((f"{full}.weight", mod.weight))

        for target_name in sorted(ATTN_LINEAR_NAMES | MLP_LINEAR_NAMES):
            if quant_mode == "bf16":
                mod = linear_cls(dtype=torch_stub.bfloat16, device=device, ptr=300)
            elif quant_mode == "int8":
                mod = bnb_stub.nn.Linear8bitLt(dtype="torch.int8", device=device, ptr=300)
            else:
                mod = bnb_stub.nn.Linear4bit(
                    dtype="torch.uint8", device=device, ptr=300, quant_type=nf4_quant_type
                )
            full = f"model.layers.{layer_idx}.block.{target_name}"
            modules.append((full, mod))
            params.append((f"{full}.weight", mod.weight))

    inner = types.SimpleNamespace(
        embed_tokens=embed_tokens,
        embed_tokens_per_layer=embed_ple,
        per_layer_model_projection=ple_model_proj,
    )
    return types.SimpleNamespace(
        config=types.SimpleNamespace(num_hidden_layers=num_layers),
        model=inner,
        lm_head=lm_head,
        named_modules=lambda: list(modules),
        named_parameters=lambda: list(params),
    )


@pytest.mark.parametrize("quant_mode", ["bf16", "int8", "nf4"])
def test_audit_quantized_model_passes_valid_models_and_catches_violations(
    quant_mode: str,
) -> None:
    torch_stub, bnb_stub = _build_stub_ml_libs()
    valid_model = _build_stub_gemma4(torch_stub, bnb_stub, quant_mode, num_layers=2)
    report = audit_quantized_model(
        valid_model,
        quant_mode,  # type: ignore[arg-type]
        require_cuda=True,
        expected_num_layers=2,
        torch_mod=torch_stub,
        bnb_mod=bnb_stub,
    )
    assert report["passed"] is True
    assert report["all_params_on_cuda0"] is True
    assert report["lm_head_tied_to_embed_tokens"] is True
    assert report["counts"]["ple_total_bf16"] == 5

    # Violation 1: CPU offload caught immediately.
    cpu_model = _build_stub_gemma4(torch_stub, bnb_stub, quant_mode, num_layers=2, device="cpu")
    with pytest.raises(RuntimeError, match="expected cuda:0"):
        audit_quantized_model(
            cpu_model,
            quant_mode,  # type: ignore[arg-type]
            require_cuda=True,
            torch_mod=torch_stub,
            bnb_mod=bnb_stub,
        )

    # Violation 2: quantized lm_head caught.
    bad_lm = _build_stub_gemma4(
        torch_stub, bnb_stub, quant_mode, num_layers=2, quantize_lm_head=True
    )
    with pytest.raises(RuntimeError, match="lm_head"):
        audit_quantized_model(
            bad_lm,
            quant_mode,  # type: ignore[arg-type]
            require_cuda=True,
            torch_mod=torch_stub,
            bnb_mod=bnb_stub,
        )

    # Violation 3: untied lm_head caught.
    untied = _build_stub_gemma4(torch_stub, bnb_stub, quant_mode, num_layers=2, tie_lm_head=False)
    with pytest.raises(RuntimeError, match="NOT tied"):
        audit_quantized_model(
            untied,
            quant_mode,  # type: ignore[arg-type]
            require_cuda=True,
            torch_mod=torch_stub,
            bnb_mod=bnb_stub,
        )

    # Violation 4: quantized PLE caught.
    bad_ple = _build_stub_gemma4(
        torch_stub, bnb_stub, quant_mode, num_layers=2, quantize_ple=True
    )
    with pytest.raises(RuntimeError, match="per_layer_model_projection"):
        audit_quantized_model(
            bad_ple,
            quant_mode,  # type: ignore[arg-type]
            require_cuda=True,
            torch_mod=torch_stub,
            bnb_mod=bnb_stub,
        )

    # Non-zero CUDA device audit passes when expected_cuda_index matches (WARN-5).
    cuda1_model = _build_stub_gemma4(
        torch_stub, bnb_stub, quant_mode, num_layers=2, device="cuda:1"
    )
    rep_cuda1 = audit_quantized_model(
        cuda1_model,
        quant_mode,  # type: ignore[arg-type]
        require_cuda=True,
        expected_cuda_index=1,
        expected_num_layers=2,
        torch_mod=torch_stub,
        bnb_mod=bnb_stub,
    )
    assert rep_cuda1["passed"] is True
    assert rep_cuda1["expected_cuda_device"] == "cuda:1"
    assert rep_cuda1["all_params_on_target_cuda"] is True
    assert rep_cuda1["all_params_on_cuda0"] is False
    with pytest.raises(RuntimeError, match="expected cuda:1"):
        audit_quantized_model(
            valid_model,
            quant_mode,  # type: ignore[arg-type]
            require_cuda=True,
            expected_cuda_index=1,
            expected_num_layers=2,
            torch_mod=torch_stub,
            bnb_mod=bnb_stub,
        )


@pytest.mark.asyncio
async def test_local_hf_lazy_import_missing_extras_and_stubbed_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = LocalTransformersBackend(quantization="nf4")
    assert isinstance(backend, InferenceBackend)
    assert backend.backend_type == "local_transformers"
    assert not backend.is_loaded
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
    assert "bitsandbytes" not in sys.modules

    # Missing optional extras -> actionable BackendUnavailableError.
    with pytest.raises(BackendUnavailableError, match='phenocel\\[inference-local\\]'):
        await backend.generate_stage1(SAMPLE_PROMPT, SamplingParams(n_repeats=1))

    # Full stubbed load + generate cycle without real PyTorch installed.
    torch_stub, bnb_stub = _build_stub_ml_libs()

    class _FakeTensor:
        def __init__(self, rows: list[list[int]]) -> None:
            self._rows = rows

        def __getitem__(self, key: tuple[int, slice]) -> Any:
            row_idx, col_slice = key
            sliced = self._rows[row_idx][col_slice]
            return types.SimpleNamespace(tolist=lambda: list(sliced))

    class _InferenceMode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    torch_stub.tensor = lambda data, dtype=None, device=None: _FakeTensor(data)
    torch_stub.inference_mode = _InferenceMode
    torch_stub.manual_seed = lambda seed: None
    torch_stub.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
        manual_seed_all=lambda seed: None,
        empty_cache=lambda: None,
    )

    stub_model = _build_stub_gemma4(torch_stub, bnb_stub, "nf4", num_layers=2)
    captured: dict[str, Any] = {}

    def _eval() -> Any:
        captured["eval_called"] = True
        return stub_model

    def _generate(input_ids: Any, attention_mask: Any, generation_config: Any) -> Any:
        captured["gen_cfg"] = generation_config
        captured["padded_len"] = len(input_ids._rows[0])
        out_rows = [row + [50, 51, 106, 0] for row in input_ids._rows]
        return _FakeTensor(out_rows)

    stub_model.eval = _eval
    stub_model.generate = _generate

    class _StubTokenizer:
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0
        padding_side = "right"

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 106 if tok == "<turn|>" else -1

        def __call__(self, text: str, *, add_special_tokens: bool = True) -> dict[str, list[int]]:
            captured["add_special_tokens"] = add_special_tokens
            return {"input_ids": [2, 10, 11]}

        def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
            captured["decoded_ids"] = ids
            return "+MYC -EGFR"

    def _from_pretrained_model(src: str, **kwargs: Any) -> Any:
        captured["model_kwargs"] = kwargs
        return stub_model

    def _from_pretrained_tok(src: str, **kwargs: Any) -> Any:
        return _StubTokenizer()

    transformers_stub = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=_from_pretrained_tok),
        AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=_from_pretrained_model),
        BitsAndBytesConfig=lambda **kw: types.SimpleNamespace(**kw),
        GenerationConfig=lambda **kw: types.SimpleNamespace(**kw),
    )

    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "torch":
            return torch_stub
        if name == "transformers":
            return transformers_stub
        if name == "bitsandbytes":
            return bnb_stub
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    local = LocalTransformersBackend(quantization="nf4", device="cuda:0")
    gens = await local.generate_stage1_batch(
        [SAMPLE_PROMPT], SamplingParams(n_repeats=1, max_new_tokens=64, seed=123)
    )
    assert len(gens) == 1
    assert gens[0].raw_text == "+MYC -EGFR"
    assert gens[0].finish_reason == "eos_or_eot"
    assert gens[0].generated_tokens == 3
    assert gens[0].quantization == "nf4"
    assert gens[0].precision_warning is not None
    assert captured["add_special_tokens"] is False
    assert captured["eval_called"] is True
    assert captured["model_kwargs"]["device_map"] == {"": 0}
    assert captured["model_kwargs"]["attn_implementation"] == "sdpa"
    assert "lm_head" in captured["model_kwargs"]["quantization_config"].llm_int8_skip_modules
    assert captured["gen_cfg"].eos_token_id == [1, 106]
    assert local.is_loaded
    await local.aclose()
    assert not local.is_loaded
