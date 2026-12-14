"""Backward-compatibility re-export shim for ``phenocel.predictors.cellgemma.remote_http``."""

from phenocel.predictors.cellgemma.remote_http import (
    DEFAULT_TIMEOUT,
    HEALTH_ENDPOINT_PATH,
    NON_RETRYABLE_STATUS_CODES,
    RETRYABLE_STATUS_CODES,
    STAGE1_ENDPOINT_PATH,
    RemoteHTTPBackend,
    RemoteHTTPError,
)

__all__ = [
    "DEFAULT_TIMEOUT",
    "HEALTH_ENDPOINT_PATH",
    "NON_RETRYABLE_STATUS_CODES",
    "RETRYABLE_STATUS_CODES",
    "RemoteHTTPBackend",
    "RemoteHTTPError",
    "STAGE1_ENDPOINT_PATH",
]
