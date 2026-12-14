"""Backward-compatibility re-export shim for ``phenocel.predictors.cellgemma.base``."""

from phenocel.predictors.cellgemma.base import (
    ENV_BACKEND,
    ENV_LOCAL_DEVICE,
    ENV_LOCAL_MODEL_PATH,
    ENV_LOCAL_QUANTIZATION,
    ENV_REMOTE_TOKEN,
    ENV_REMOTE_URL,
    MODEL_ID,
    MODEL_REVISION,
    BackendUnavailableError,
    InferenceBackend,
    NullBackend,
    SamplingParams,
    Stage1Generation,
    create_backend_from_env,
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
