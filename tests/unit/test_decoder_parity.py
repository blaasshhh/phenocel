"""Numerical parity tests for NumPyExpressionDecoder vs official PyTorch oracle."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from phenocel.inference import NumPyExpressionDecoder, apply_soft_clamp

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"
DECODERS_DIR = FIXTURES_DIR / "decoders"
ORACLE_PATH = FIXTURES_DIR / "decoder_oracle_outputs.json"


def _decode_float_list(values: list[float | str]) -> np.ndarray[Any, np.dtype[np.float32]]:
    parsed = [np.nan if v == "NaN" else float(v) for v in values]
    return np.asarray(parsed, dtype=np.float32)


def test_decoder_fixture_provenance_and_exact_byte_size() -> None:
    provenance = json.loads((DECODERS_DIR / "PROVENANCE.json").read_text(encoding="utf-8"))
    assert provenance["source_repo"] == "google/cellgemma-e4b"
    assert provenance["revision"] == "6212145e0131d3744171739ea5232afc6aaa7c76"
    assert provenance["license"] == "Apache-2.0"

    for dataset in ("tahoe", "k562"):
        weights_path = DECODERS_DIR / dataset / "model.safetensors"
        assert weights_path.stat().st_size == 12100

        for fname in ("config.json", "model.safetensors"):
            rel = f"{dataset}/{fname}"
            raw = (DECODERS_DIR / rel).read_bytes()
            meta = provenance["files"][rel]
            assert len(raw) == meta["size_bytes"]
            assert hashlib.sha256(raw).hexdigest() == meta["sha256"]


@pytest.mark.parametrize("dataset", ["tahoe", "k562"])
@pytest.mark.parametrize(
    "case_name",
    [
        "mixed_normal",
        "empty",
        "up_only",
        "down_only",
        "duplicate_and_conflict",
        "baseline_zero",
        "baseline_eps_boundary",
    ],
)
def test_decoder_parity_against_saved_pytorch_oracle(dataset: str, case_name: str) -> None:
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    case = oracle["decoders"][dataset][case_name]
    decoder = NumPyExpressionDecoder.from_dir(DECODERS_DIR / dataset)

    ctrl = np.asarray(case["ctrl_expr"], dtype=np.float32)
    baseline = np.asarray(case["baseline"], dtype=np.float32)
    expected_expr = _decode_float_list(case["expected_predicted_expr"])
    expected_lfc = _decode_float_list(case["expected_predicted_lfc"])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        pred_expr, pred_lfc = decoder.reconstruct(
            case["stage1_text"], case["genes"], ctrl, baseline
        )

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []

    assert pred_expr.dtype == np.float32
    assert pred_lfc.dtype == np.float32
    assert np.allclose(pred_expr, expected_expr, atol=1e-5, rtol=1e-5, equal_nan=True)
    assert np.allclose(pred_lfc, expected_lfc, atol=1e-5, rtol=1e-5, equal_nan=True)
    assert np.all(np.isfinite(pred_expr))
    assert np.all(pred_expr >= 0.0)


@pytest.mark.parametrize("case_name", ["extreme_activations", "baseline_eps_boundary"])
def test_apply_soft_clamp_parity_and_non_negativity_zero_warnings(case_name: str) -> None:
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    case = oracle["soft_clamp_cases"][case_name]

    raw_x = np.asarray(case["raw_x"], dtype=np.float32)
    ctrl = np.asarray(case["control_expression"], dtype=np.float32)
    expected = _decode_float_list(case["expected_delta"]).reshape(-1, 1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        actual = apply_soft_clamp(raw_x, ctrl)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert actual.dtype == np.float32
    assert np.allclose(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=True)

    # Verify strict non-negativity for extreme negative activations (-1000.0).
    neg_mask = raw_x == np.float32(-1000.0)
    if np.any(neg_mask):
        reconstructed = ctrl[neg_mask].reshape(-1, 1) + actual[neg_mask]
        assert np.all(np.isfinite(reconstructed))
        assert np.all(reconstructed >= 0.0)


def test_reconstruct_tuple_input_and_empty_forward_batch() -> None:
    decoder = NumPyExpressionDecoder.from_dir(DECODERS_DIR / "tahoe")
    empty_out = decoder.forward(
        np.empty((0, 12), dtype=np.float32),
        np.empty((0,), dtype=np.float32),
    )
    assert empty_out.shape == (0, 1)
    assert empty_out.dtype == np.float32

    genes = ["MYC", "EGFR", "TP53"]
    ctrl = np.array([1.0, 0.8, 0.4], dtype=np.float32)
    baseline = np.array([1.1, 0.7, 0.5], dtype=np.float32)
    expr_str, lfc_str = decoder.reconstruct("+MYC -EGFR +OOV", genes, ctrl, baseline)
    expr_tup, lfc_tup = decoder.reconstruct((["myc", "oov"], ["egfr"]), genes, ctrl, baseline)
    np.testing.assert_array_equal(expr_str, expr_tup)
    np.testing.assert_array_equal(lfc_str, lfc_tup)


def test_bn0_mlp0_consistency_validation_and_single_bn_application(tmp_path: Path) -> None:
    src_weights = DECODERS_DIR / "tahoe" / "model.safetensors"
    tensors = load_file(str(src_weights))

    # 1. Perturbing mlp.0.weight relative to bn0.weight must raise ValueError.
    corrupted = {k: v.copy() for k, v in tensors.items()}
    corrupted["mlp.0.weight"] = corrupted["mlp.0.weight"] + np.float32(0.01)
    corrupted_path = tmp_path / "corrupted.safetensors"
    save_file(corrupted, str(corrupted_path))
    with pytest.raises(ValueError, match="Mismatched BatchNorm1d"):
        NumPyExpressionDecoder.from_safetensors(corrupted_path)

    # 2. Removing duplicate mlp.0.* or bn0.* yields identical predictions (BN applied once).
    only_bn0 = {k: v for k, v in tensors.items() if not k.startswith("mlp.0.")}
    only_mlp0 = {k: v for k, v in tensors.items() if not k.startswith("bn0.")}
    only_bn0_path = tmp_path / "only_bn0.safetensors"
    only_mlp0_path = tmp_path / "only_mlp0.safetensors"
    save_file(only_bn0, str(only_bn0_path))
    save_file(only_mlp0, str(only_mlp0_path))

    dec_full = NumPyExpressionDecoder.from_safetensors(src_weights)
    dec_bn0 = NumPyExpressionDecoder.from_safetensors(only_bn0_path)
    dec_mlp0 = NumPyExpressionDecoder.from_safetensors(only_mlp0_path)

    feats = np.array(
        [[1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    ctrl = np.array([1.25], dtype=np.float32)
    out_full = dec_full.forward(feats, ctrl)
    np.testing.assert_array_equal(out_full, dec_bn0.forward(feats, ctrl))
    np.testing.assert_array_equal(out_full, dec_mlp0.forward(feats, ctrl))


@pytest.mark.torch_oracle
@pytest.mark.parametrize("dataset", ["tahoe", "k562"])
def test_live_pytorch_expression_decoder_parity(dataset: str) -> None:
    torch = pytest.importorskip("torch")
    import safetensors.torch as st_torch
    import torch.nn as nn

    # Verbatim Google ExpressionDecoder (google/cellgemma-e4b rev 6212145e...)
    class ExpressionDecoder(nn.Module):
        def __init__(
            self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers: list[nn.Module] = [self.bn0]
            d = input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(
            self, features: Any, control_expression: Any
        ) -> Any:
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    cfg = json.loads((DECODERS_DIR / dataset / "config.json").read_text(encoding="utf-8"))
    weights_path = DECODERS_DIR / dataset / "model.safetensors"

    torch_dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    torch_dec.load_state_dict(st_torch.load_file(str(weights_path)))
    torch_dec.eval()
    numpy_dec = NumPyExpressionDecoder.from_dir(DECODERS_DIR / dataset)

    rng = np.random.default_rng(2026)
    n_samples = 256
    is_up = rng.integers(0, 2, size=(n_samples, 1)).astype(np.float32)
    ranks = rng.integers(0, 200, size=(n_samples, 1)).astype(np.float32)
    n_up = rng.integers(1, 250, size=(n_samples, 1)).astype(np.float32)
    n_down = rng.integers(1, 250, size=(n_samples, 1)).astype(np.float32)
    task_oh = np.tile(np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.float32), (n_samples, 1))
    feats = np.concatenate([is_up, ranks, n_up, n_down, task_oh], axis=1)
    ctrl = rng.uniform(0.0, 6.5, size=(n_samples,)).astype(np.float32)
    ctrl[:4] = np.array([0.0, 1e-6, 0.5, 5.0], dtype=np.float32)

    with torch.no_grad():
        torch_out = torch_dec(torch.from_numpy(feats), torch.from_numpy(ctrl)).cpu().numpy()
    numpy_out = numpy_dec.forward(feats, ctrl)

    max_abs_err = float(np.nanmax(np.abs(numpy_out - torch_out)))
    print(f"[{dataset}] live PyTorch max_abs_err = {max_abs_err:.3e}")
    assert np.allclose(numpy_out, torch_out, atol=1e-5, rtol=1e-5, equal_nan=True)
    assert max_abs_err < 1e-5


def test_reconstruct_rejects_negative_baseline_and_non_finite_inputs() -> None:
    decoder = NumPyExpressionDecoder.from_dir(DECODERS_DIR / "tahoe")
    genes = ["MYC", "EGFR"]
    ctrl = np.array([1.0, 0.5], dtype=np.float32)

    with pytest.raises(ValueError, match="non-negative"):
        decoder.reconstruct("+MYC", genes, ctrl, np.array([1.0, -0.1], dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        decoder.reconstruct("+MYC", genes, np.array([float("nan"), 0.5], dtype=np.float32), ctrl)
    with pytest.raises(ValueError, match="finite"):
        decoder.reconstruct("+MYC", genes, ctrl, np.array([1.0, float("inf")], dtype=np.float32))
