"""Canonical error codes, metadata, and application exception aligned with docs/09."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from cv_edge_sdk.observability.errors import (
    DEFAULT_ERROR_REGISTRY,
    ErrorRegistry,
)
from cv_edge_sdk.observability.errors import (
    AppError as SdkAppError,
)
from cv_edge_sdk.observability.errors import (
    ErrorMeta as SdkErrorMeta,
)


class ErrorCode(StrEnum):
    """Standardized CV_<SUBSYSTEM>_<NNN> error codes from docs/09."""

    # Ingest
    CV_INGEST_001 = "CV_INGEST_001"
    CV_INGEST_002 = "CV_INGEST_002"
    CV_INGEST_003 = "CV_INGEST_003"
    CV_INGEST_004 = "CV_INGEST_004"
    # Model
    CV_MODEL_001 = "CV_MODEL_001"
    CV_MODEL_002 = "CV_MODEL_002"
    CV_MODEL_003 = "CV_MODEL_003"
    CV_MODEL_004 = "CV_MODEL_004"
    CV_MODEL_005 = "CV_MODEL_005"
    # SCT
    CV_TRACK_001 = "CV_TRACK_001"
    CV_TRACK_002 = "CV_TRACK_002"
    CV_TRACK_003 = "CV_TRACK_003"
    CV_TRACK_004 = "CV_TRACK_004"
    # MTMC
    CV_MTMC_001 = "CV_MTMC_001"
    CV_MTMC_002 = "CV_MTMC_002"
    CV_MTMC_003 = "CV_MTMC_003"
    CV_MTMC_004 = "CV_MTMC_004"
    CV_MTMC_005 = "CV_MTMC_005"
    # Bus
    CV_BUS_001 = "CV_BUS_001"
    CV_BUS_002 = "CV_BUS_002"
    CV_BUS_003 = "CV_BUS_003"
    # Rules
    CV_RULE_001 = "CV_RULE_001"
    CV_RULE_002 = "CV_RULE_002"
    CV_RULE_003 = "CV_RULE_003"
    # API
    CV_API_001 = "CV_API_001"
    CV_API_002 = "CV_API_002"
    CV_API_003 = "CV_API_003"
    CV_API_004 = "CV_API_004"
    # Cloud (v2)
    CV_CLOUD_001 = "CV_CLOUD_001"


Severity = Literal["P0", "P1", "P2", "P3"]


@dataclass(frozen=True, slots=True)
class ErrorMeta:
    """Operational metadata associated with an ErrorCode."""

    severity: Severity
    retryable: bool
    http_status: int | None = None


ERROR_META: dict[ErrorCode, ErrorMeta] = {
    ErrorCode.CV_INGEST_001: ErrorMeta("P1", True, 503),
    ErrorCode.CV_INGEST_002: ErrorMeta("P2", True, None),
    ErrorCode.CV_INGEST_003: ErrorMeta("P1", True, 503),
    ErrorCode.CV_INGEST_004: ErrorMeta("P1", False, None),
    ErrorCode.CV_MODEL_001: ErrorMeta("P0", False, None),
    ErrorCode.CV_MODEL_002: ErrorMeta("P0", False, None),
    ErrorCode.CV_MODEL_003: ErrorMeta("P0", True, None),
    ErrorCode.CV_MODEL_004: ErrorMeta("P1", False, None),
    ErrorCode.CV_MODEL_005: ErrorMeta("P2", True, None),
    ErrorCode.CV_TRACK_001: ErrorMeta("P2", False, None),
    ErrorCode.CV_TRACK_002: ErrorMeta("P2", False, None),
    ErrorCode.CV_TRACK_003: ErrorMeta("P2", True, None),
    ErrorCode.CV_TRACK_004: ErrorMeta("P1", True, None),
    ErrorCode.CV_MTMC_001: ErrorMeta("P2", False, None),
    ErrorCode.CV_MTMC_002: ErrorMeta("P1", True, 503),
    ErrorCode.CV_MTMC_003: ErrorMeta("P1", False, None),
    ErrorCode.CV_MTMC_004: ErrorMeta("P0", False, None),
    ErrorCode.CV_MTMC_005: ErrorMeta("P1", True, None),
    ErrorCode.CV_BUS_001: ErrorMeta("P1", True, 503),
    ErrorCode.CV_BUS_002: ErrorMeta("P1", True, 503),
    ErrorCode.CV_BUS_003: ErrorMeta("P2", False, None),
    ErrorCode.CV_RULE_001: ErrorMeta("P1", True, None),
    ErrorCode.CV_RULE_002: ErrorMeta("P3", False, 400),
    ErrorCode.CV_RULE_003: ErrorMeta("P2", True, None),
    ErrorCode.CV_API_001: ErrorMeta("P3", False, 400),
    ErrorCode.CV_API_002: ErrorMeta("P3", False, 404),
    ErrorCode.CV_API_003: ErrorMeta("P3", True, 429),
    ErrorCode.CV_API_004: ErrorMeta("P1", True, 503),
    ErrorCode.CV_CLOUD_001: ErrorMeta("P2", True, None),
}


P1_ERROR_REGISTRY: ErrorRegistry = DEFAULT_ERROR_REGISTRY.extend(
    {
        code.value: SdkErrorMeta(
            severity=meta.severity,
            retryable=meta.retryable,
            http_status=meta.http_status,
        )
        for code, meta in ERROR_META.items()
    }
)


class AppError(SdkAppError):
    """Domain exception carrying a canonical ErrorCode and optional details."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code, message, details, registry=P1_ERROR_REGISTRY)

    @property
    def code(self) -> ErrorCode:
        """Return canonical P1 ErrorCode enum."""
        return ErrorCode(self._code)

    @property
    def meta(self) -> ErrorMeta:
        """Return the ErrorMeta entry for this exception's code."""
        return ERROR_META[self.code]


def wrap_sdk_error(exc: SdkAppError) -> AppError:
    """Translate an SDK AppError into a P1 AppError bound to P1_ERROR_REGISTRY."""
    if isinstance(exc, AppError):
        return exc
    try:
        mapped = ErrorCode(exc.code_str)
    except ValueError:
        mapped = ErrorCode.CV_API_001
    return AppError(mapped, exc.message, details=dict(exc.details))
