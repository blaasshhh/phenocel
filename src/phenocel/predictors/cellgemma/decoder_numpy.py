"""Pure-NumPy Stage 2 ExpressionDecoder for google/cellgemma-e4b.

Loads the 12.1 KB ``decoders/<dataset>/model.safetensors`` artifact via
``safetensors.numpy`` and reproduces the official PyTorch ``ExpressionDecoder``
forward pass (BatchNorm1d in eval mode + Linear/ReLU MLP + exponential
soft-clamp) strictly in float32 NumPy with zero PyTorch dependency.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from safetensors.numpy import load_file

from phenocel.predictors.cellgemma.prompt_builder import parse_stage1_genes

_BN_FIELDS: Final[tuple[str, ...]] = ("weight", "bias", "running_mean", "running_var")
_MEAN_GLOBAL_TASK_OH: Final[tuple[float, ...]] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def apply_soft_clamp(
    raw_x: NDArray[Any],
    control_expression: NDArray[Any],
    *,
    max_exp_arg: float = 88.0,
    eps: float = 1e-6,
) -> NDArray[np.float32]:
    """Apply the official ELU-like exponential soft-clamp scaled by baseline expression."""
    x = np.asarray(raw_x, dtype=np.float32).reshape(-1, 1)
    ctrl = np.asarray(control_expression, dtype=np.float32).reshape(-1, 1)
    if x.shape != ctrl.shape:
        raise ValueError(
            "raw_x and control_expression must have identical lengths "
            f"(got {x.shape[0]} and {ctrl.shape[0]})"
        )

    eps32 = np.float32(eps)
    max_arg32 = np.float32(max_exp_arg)
    ctrl_safe = ctrl - np.where(x >= np.float32(0.0), eps32, -eps32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        exp_term = np.minimum(x / ctrl_safe, max_arg32)
        neg_delta = ctrl_safe * (np.exp(exp_term) - np.float32(1.0))
    clamped: NDArray[np.float32] = np.where(x > np.float32(0.0), x, neg_delta) + eps32
    return clamped.astype(np.float32, copy=False)


class NumPyExpressionDecoder:
    """Pure-NumPy replica of the official ``google/cellgemma-e4b`` Stage 2 MLP decoder."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: Sequence[int],
        bn_weight: NDArray[Any],
        bn_bias: NDArray[Any],
        bn_running_mean: NDArray[Any],
        bn_running_var: NDArray[Any],
        linear_layers: Sequence[tuple[NDArray[Any], NDArray[Any]]],
        bn_eps: float = 1e-5,
        max_exp_arg: float = 88.0,
    ) -> None:
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1 (got {input_dim})")
        hidden_tuple = tuple(int(h) for h in hidden_dims)
        if any(h < 1 for h in hidden_tuple):
            raise ValueError(f"all hidden_dims entries must be >= 1 (got {hidden_tuple})")
        if bn_eps <= 0.0:
            raise ValueError(f"bn_eps must be > 0 (got {bn_eps})")

        bn_dim = input_dim + 1
        self._bn_weight = _as_1d_f32(bn_weight, bn_dim, "bn_weight")
        self._bn_bias = _as_1d_f32(bn_bias, bn_dim, "bn_bias")
        self._bn_running_mean = _as_1d_f32(bn_running_mean, bn_dim, "bn_running_mean")
        self._bn_running_var = _as_1d_f32(bn_running_var, bn_dim, "bn_running_var")

        expected_dims = [bn_dim, *hidden_tuple, 1]
        if len(linear_layers) != len(expected_dims) - 1:
            raise ValueError(
                f"Expected {len(expected_dims) - 1} linear layers for hidden_dims={hidden_tuple}, "
                f"got {len(linear_layers)}"
            )

        validated_layers: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
        for idx, (weight, bias) in enumerate(linear_layers):
            in_features = expected_dims[idx]
            out_features = expected_dims[idx + 1]
            w_arr = np.asarray(weight, dtype=np.float32)
            b_arr = np.asarray(bias, dtype=np.float32)
            if w_arr.shape != (out_features, in_features):
                raise ValueError(
                    f"linear_layers[{idx}] weight must have shape {(out_features, in_features)} "
                    f"(got {w_arr.shape})"
                )
            if b_arr.shape != (out_features,):
                raise ValueError(
                    f"linear_layers[{idx}] bias must have shape {(out_features,)} "
                    f"(got {b_arr.shape})"
                )
            validated_layers.append((w_arr, b_arr))

        self.input_dim: int = input_dim
        self.hidden_dims: tuple[int, ...] = hidden_tuple
        self.bn_eps: float = bn_eps
        self.max_exp_arg: float = max_exp_arg
        self._linear_layers: tuple[tuple[NDArray[np.float32], NDArray[np.float32]], ...] = tuple(
            validated_layers
        )

    @classmethod
    def from_safetensors(
        cls,
        weights_path: str | Path,
        *,
        input_dim: int = 12,
        hidden_dims: Sequence[int] = (32, 32, 32),
        bn_eps: float = 1e-5,
        max_exp_arg: float = 88.0,
    ) -> NumPyExpressionDecoder:
        """Load decoder weights directly from ``model.safetensors`` using ``safetensors.numpy``."""
        path = Path(weights_path)
        tensors: dict[str, NDArray[Any]] = load_file(str(path))

        has_bn0 = all(f"bn0.{field}" in tensors for field in _BN_FIELDS)
        has_mlp0 = all(f"mlp.0.{field}" in tensors for field in _BN_FIELDS)

        if has_bn0 and has_mlp0:
            for field in _BN_FIELDS:
                if not np.array_equal(tensors[f"bn0.{field}"], tensors[f"mlp.0.{field}"]):
                    raise ValueError(
                        f"Mismatched BatchNorm1d tensor bn0.{field} vs mlp.0.{field} in {path}"
                    )
            bn_prefix = "bn0"
        elif has_bn0:
            bn_prefix = "bn0"
        elif has_mlp0:
            bn_prefix = "mlp.0"
        else:
            raise KeyError(
                f"Missing BatchNorm1d tensors (bn0.* or mlp.0.*) in {path}"
            )

        hidden_tuple = tuple(int(h) for h in hidden_dims)
        linear_layers: list[tuple[NDArray[Any], NDArray[Any]]] = []
        for layer_idx in range(len(hidden_tuple) + 1):
            seq_idx = 2 * layer_idx + 1
            weight_key = f"mlp.{seq_idx}.weight"
            bias_key = f"mlp.{seq_idx}.bias"
            if weight_key not in tensors or bias_key not in tensors:
                raise KeyError(f"Missing linear layer tensors {weight_key}/{bias_key} in {path}")
            linear_layers.append((tensors[weight_key], tensors[bias_key]))

        return cls(
            input_dim=input_dim,
            hidden_dims=hidden_tuple,
            bn_weight=tensors[f"{bn_prefix}.weight"],
            bn_bias=tensors[f"{bn_prefix}.bias"],
            bn_running_mean=tensors[f"{bn_prefix}.running_mean"],
            bn_running_var=tensors[f"{bn_prefix}.running_var"],
            linear_layers=linear_layers,
            bn_eps=bn_eps,
            max_exp_arg=max_exp_arg,
        )

    @classmethod
    def from_dir(
        cls,
        decoder_dir: str | Path,
        *,
        bn_eps: float = 1e-5,
        max_exp_arg: float = 88.0,
    ) -> NumPyExpressionDecoder:
        """Load ``config.json`` and ``model.safetensors`` from a decoder directory."""
        directory = Path(decoder_dir)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        return cls.from_safetensors(
            directory / "model.safetensors",
            input_dim=int(config["input_dim"]),
            hidden_dims=tuple(int(h) for h in config["hidden_dims"]),
            bn_eps=bn_eps,
            max_exp_arg=max_exp_arg,
        )

    def forward(
        self,
        features: NDArray[Any],
        control_expression: NDArray[Any],
    ) -> NDArray[np.float32]:
        """Run the eval-mode Stage 2 MLP forward pass and exponential soft-clamp."""
        feat = np.asarray(features, dtype=np.float32)
        if feat.ndim != 2 or feat.shape[1] != self.input_dim:
            raise ValueError(
                f"features must have shape (N, {self.input_dim}) (got {feat.shape})"
            )
        ctrl = np.asarray(control_expression, dtype=np.float32).reshape(-1, 1)
        if ctrl.shape[0] != feat.shape[0]:
            raise ValueError(
                f"control_expression length ({ctrl.shape[0]}) must match features batch size "
                f"({feat.shape[0]})"
            )
        if feat.shape[0] == 0:
            return np.empty((0, 1), dtype=np.float32)

        z = np.concatenate([feat, ctrl], axis=1)
        x = (
            (z - self._bn_running_mean)
            / np.sqrt(self._bn_running_var + np.float32(self.bn_eps))
            * self._bn_weight
            + self._bn_bias
        )
        for weight, bias in self._linear_layers[:-1]:
            x = np.maximum(np.float32(0.0), x @ weight.T + bias)
        w_out, b_out = self._linear_layers[-1]
        raw_x = x @ w_out.T + b_out
        return apply_soft_clamp(raw_x, ctrl, max_exp_arg=self.max_exp_arg)

    def reconstruct(
        self,
        stage1_output: str | tuple[Sequence[str], Sequence[str]],
        genes: Sequence[str],
        ctrl_expr: NDArray[Any],
        baseline: NDArray[Any],
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Reconstruct ``(predicted_expr, predicted_lfc)`` from Stage 1 residual predictions."""
        ctrl_f32 = np.asarray(ctrl_expr, dtype=np.float32)
        baseline_f32 = np.asarray(baseline, dtype=np.float32)
        if ctrl_f32.ndim != 1 or baseline_f32.ndim != 1:
            raise ValueError("ctrl_expr and baseline must be 1D arrays")
        if ctrl_f32.shape[0] != len(genes) or baseline_f32.shape[0] != len(genes):
            raise ValueError(
                "ctrl_expr, baseline, and genes must have identical lengths "
                f"(got {ctrl_f32.shape[0]}, {baseline_f32.shape[0]}, {len(genes)})"
            )
        if not np.all(np.isfinite(ctrl_f32)) or not np.all(np.isfinite(baseline_f32)):
            raise ValueError("ctrl_expr and baseline must contain only finite values")
        if np.any(baseline_f32 < np.float32(0.0)):
            raise ValueError("baseline expression values must be non-negative (>= 0.0)")

        gene_to_idx: dict[str, int] = {gene.upper(): idx for idx, gene in enumerate(genes)}
        if isinstance(stage1_output, str):
            up, down = parse_stage1_genes(stage1_output, gene_to_idx)
        else:
            raw_up, raw_down = stage1_output
            up = [gene.upper() for gene in raw_up if gene.upper() in gene_to_idx]
            down = [gene.upper() for gene in raw_down if gene.upper() in gene_to_idx]

        residual_vec = np.zeros_like(baseline_f32, dtype=np.float32)
        if up or down:
            feats_list: list[list[float]] = []
            idxs: list[int] = []
            n_up = float(len(up))
            n_down = float(len(down))
            for is_up, gene_list in ((1.0, up), (0.0, down)):
                for rank, gene in enumerate(gene_list):
                    idx = gene_to_idx[gene]
                    feats_list.append([is_up, float(rank), n_up, n_down, *_MEAN_GLOBAL_TASK_OH])
                    idxs.append(idx)

            feats = np.asarray(feats_list, dtype=np.float32)
            ctrl_vals = baseline_f32[idxs]
            deltas = self.forward(feats, ctrl_vals)
            residual_vec[idxs] = deltas.reshape(-1)

        predicted_expr: NDArray[np.float32] = (baseline_f32 + residual_vec).astype(
            np.float32, copy=False
        )
        predicted_lfc: NDArray[np.float32] = (predicted_expr - ctrl_f32).astype(
            np.float32, copy=False
        )
        return predicted_expr, predicted_lfc


def _as_1d_f32(array: NDArray[Any], expected_len: int, name: str) -> NDArray[np.float32]:
    arr = np.asarray(array, dtype=np.float32)
    if arr.shape != (expected_len,):
        raise ValueError(f"{name} must have shape {(expected_len,)} (got {arr.shape})")
    return arr


__all__ = [
    "NumPyExpressionDecoder",
    "apply_soft_clamp",
]
