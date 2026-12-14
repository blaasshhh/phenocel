"""Backward-compatibility re-export shim for ``phenocel.predictors.cellgemma.cache``."""

from phenocel.predictors.cellgemma.cache import (
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    ENV_CACHE_DIR,
    InferenceCache,
    InferenceCacheEntry,
    default_cache_dir,
    default_inference_cache_path,
)

__all__ = [
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_P",
    "ENV_CACHE_DIR",
    "InferenceCache",
    "InferenceCacheEntry",
    "default_cache_dir",
    "default_inference_cache_path",
]
