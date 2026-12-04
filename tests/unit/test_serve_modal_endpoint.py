"""CPU unit tests for scripts/serve_modal_endpoint.py (Modal 1.7.0 hygiene + ASGI contract)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from phenocel.inference.backends import RemoteHTTPBackend, SamplingParams

REPO_ROOT = Path(__file__).resolve().parents[2]
ENDPOINT_SCRIPT = REPO_ROOT / "scripts" / "serve_modal_endpoint.py"

if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import serve_modal_endpoint as sme  # noqa: E402

VALID_PROMPT = (
    "<bos><|turn>user\n"
    "Examine how the single-cell sample responds.\n\n"
    "Source: MYC EGFR\n\n"
    "Mean Global prediction: MYC EGFR\n"
    "Target: <turn|>\n<|turn>model\n"
)


def test_modal_170_hygiene_and_zero_unconditional_heavy_imports() -> None:
    source = ENDPOINT_SCRIPT.read_text(encoding="utf-8")
    assert "\r\n" not in source
    tree = ast.parse(source, filename=str(ENDPOINT_SCRIPT))

    # 1. NO `from __future__ import annotations` (breaks Modal 1.7.0 modal.parameter()).
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            names = [alias.name for alias in node.names]
            assert "annotations" not in names, (
                "from __future__ import annotations is forbidden in Modal 1.7.0 scripts"
            )

    # 2. NO unconditional top-level imports of modal, torch, transformers, vllm, starlette, fastapi.
    forbidden_top = {"modal", "torch", "transformers", "vllm", "starlette", "fastapi"}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                assert alias.name.split(".")[0] not in forbidden_top
        elif isinstance(stmt, ast.ImportFrom) and stmt.module is not None:
            assert stmt.module.split(".")[0] not in forbidden_top

    # 3. NO `float` annotations on any `modal.parameter(...)` assignment.
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "parameter"
        ):
            ann_src = ast.unparse(node.annotation)
            assert ann_src in {"int", "str", "bytes", "bool"}, (
                f"Modal 1.7.0 parameter has unsupported annotation {ann_src!r}"
            )


def test_prompt_and_request_validators_and_json_sanitization() -> None:
    assert sme.validate_gemma4_turn_prompt(VALID_PROMPT) == VALID_PROMPT

    with pytest.raises(ValueError, match="think"):
        sme.validate_gemma4_turn_prompt(VALID_PROMPT.replace("Target: ", "<|think|>Target: "))
    with pytest.raises(ValueError, match="Gemma 4 turn template"):
        sme.validate_gemma4_turn_prompt("plain prompt without wrapper")
    with pytest.raises(ValueError, match="nested control token"):
        sme.validate_gemma4_turn_prompt(
            "<bos><|turn>user\nhello <bos> world<turn|>\n<|turn>model\n"
        )

    req = sme.validate_stage1_request({"prompts": [VALID_PROMPT], "n_repeats": 2, "seed": 9})
    assert req["prompts"] == [VALID_PROMPT]
    assert req["temperature"] == 0.7
    assert req["top_p"] == 0.95
    assert req["top_k"] == 64
    assert req["max_new_tokens"] == 4096
    assert req["n_repeats"] == 2
    assert req["seed"] == 9

    assert sme.sanitize_json_payload({"a": 1, "b": ["ok"]}) == {"a": 1, "b": ["ok"]}
    with pytest.raises(ValueError):
        sme.sanitize_json_payload({"bad": float("nan")})

    assert sme.validate_pretokenized_ids([2, 10, 11], bos_token_id=2, max_new_tokens=16) == [
        2,
        10,
        11,
    ]
    with pytest.raises(ValueError, match="Double <bos>"):
        sme.validate_pretokenized_ids([2, 2, 11], bos_token_id=2, max_new_tokens=16)


@pytest.mark.asyncio
async def test_asgi_app_auth_validation_and_remote_http_roundtrip() -> None:
    secret = "modal-live-secret-token"

    def _sync_generator(req: dict[str, Any]) -> dict[str, Any]:
        total = len(req["prompts"]) * int(req["n_repeats"])
        return {
            "outputs": ["+MYC -EGFR" for _ in range(total)],
            "finish_reasons": ["eos_or_eot"] * total,
            "generated_tokens": [2] * total,
            "latency_s": 0.12,
            "model_id": sme.MODEL_ID,
            "model_revision": sme.MODEL_REVISION,
            "quantization": "bf16",
            "precision_warning": None,
        }

    # 1. Fail-closed 503 when expected_token is unset and allow_unauthenticated=False.
    app_unconfigured = sme.build_asgi_app(
        _sync_generator, expected_token=None, allow_unauthenticated=False
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_unconfigured), base_url="https://modal.test"
    ) as client:
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["auth_configured"] is False

        r_503 = await client.post("/v1/generate_stage1", json={"prompts": [VALID_PROMPT]})
        assert r_503.status_code == 503

    # 2. Authenticated app: 401 on bad/missing auth, 400 on bad prompts/JSON, 200 on valid.
    app_auth = sme.build_asgi_app(
        _sync_generator,
        expected_token=secret,
        allow_unauthenticated=False,
        health_metadata={"gpu_name": "NVIDIA L40S"},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_auth), base_url="https://modal.test"
    ) as client:
        r_no_auth = await client.post("/v1/generate_stage1", json={"prompts": [VALID_PROMPT]})
        assert r_no_auth.status_code == 401
        assert secret not in r_no_auth.text

        r_bad_auth = await client.post(
            "/v1/generate_stage1",
            headers={"Authorization": "Bearer wrong-token"},
            json={"prompts": [VALID_PROMPT]},
        )
        assert r_bad_auth.status_code == 401
        assert secret not in r_bad_auth.text

        # Non-ASCII Bearer token (latin-1 header) must return 401, never 500 TypeError (WARN-2).
        ok_non_ascii, code_non_ascii, _ = sme.verify_bearer_token("Bearer café", secret)
        assert ok_non_ascii is False
        assert code_non_ascii == 401
        r_non_ascii = await client.post(
            "/v1/generate_stage1",
            headers=httpx.Headers([(b"authorization", b"Bearer caf\xe9")]),
            json={"prompts": [VALID_PROMPT]},
        )
        assert r_non_ascii.status_code == 401
        assert secret not in r_non_ascii.text

        # Invalid prompt (<|think|>) -> 400
        r_think = await client.post(
            "/v1/generate_stage1",
            headers={"Authorization": f"Bearer {secret}"},
            json={"prompts": [VALID_PROMPT.replace("Target: ", "<|think|>Target: ")]},
        )
        assert r_think.status_code == 400

        # Invalid prompt (unwrapped) -> 400
        r_unwrapped = await client.post(
            "/v1/generate_stage1",
            headers={"Authorization": f"Bearer {secret}"},
            json={"prompts": ["Hello, predict genes please"]},
        )
        assert r_unwrapped.status_code == 400

        # Non-finite JSON -> 400
        r_nan = await client.post(
            "/v1/generate_stage1",
            headers={"Authorization": f"Bearer {secret}", "Content-Type": "application/json"},
            content=b'{"prompts": ["x"], "temperature": NaN}',
        )
        assert r_nan.status_code == 400

        # End-to-end contract test with RemoteHTTPBackend directly over ASGITransport!
        backend = RemoteHTTPBackend(
            base_url="https://modal.test",
            token=secret,
            client=client,
        )
        health = await backend.healthcheck()
        assert health["status"] == "ok"
        assert health["gpu_name"] == "NVIDIA L40S"
        assert health["auth_configured"] is True

        outs = await backend.generate_stage1(VALID_PROMPT, SamplingParams(n_repeats=3))
        assert outs == ["+MYC -EGFR", "+MYC -EGFR", "+MYC -EGFR"]

        batch_gens = await backend.generate_stage1_batch(
            [VALID_PROMPT, VALID_PROMPT], SamplingParams(n_repeats=5)
        )
        assert len(batch_gens) == 2
        assert all(g.raw_text == "+MYC -EGFR" for g in batch_gens)
        assert all(g.quantization == "bf16" for g in batch_gens)
        assert all(g.precision_warning is None for g in batch_gens)

    # 3. Explicit allow_unauthenticated=True with async generator works cleanly.
    async def _async_gen(req: dict[str, Any]) -> dict[str, Any]:
        return _sync_generator(req)

    app_open = sme.build_asgi_app(_async_gen, expected_token=None, allow_unauthenticated=True)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_open), base_url="https://modal.test"
    ) as client:
        r_ok = await client.post("/v1/generate_stage1", json={"prompts": [VALID_PROMPT]})
        assert r_ok.status_code == 200
        assert r_ok.json()["outputs"] == ["+MYC -EGFR"]

    # 4. Concurrent HTTP requests to a sync generator are serialized via asyncio.Lock (WARN-3).
    import asyncio
    import threading
    import time

    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def _slow_sync_generator(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight, max_in_flight
        with state_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            time.sleep(0.05)
            return _sync_generator(req)
        finally:
            with state_lock:
                in_flight -= 1

    app_serial = sme.build_asgi_app(
        _slow_sync_generator, expected_token=None, allow_unauthenticated=True
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_serial), base_url="https://modal.test"
    ) as client:
        resps = await asyncio.gather(
            client.post("/v1/generate_stage1", json={"prompts": [VALID_PROMPT]}),
            client.post("/v1/generate_stage1", json={"prompts": [VALID_PROMPT]}),
            client.post("/v1/generate_stage1", json={"prompts": [VALID_PROMPT]}),
        )
        assert all(r.status_code == 200 for r in resps)
        assert max_in_flight == 1
