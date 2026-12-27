"""Публичный интерфейс детерминированной проверки совместимости."""

from .checker import (
    CHECK_INCOMPATIBLE,
    CHECK_INSUFFICIENT_DATA,
    CHECK_NOT_APPLICABLE,
    CHECK_OK,
    CHECK_REQUIRES_CHECK,
    CHECK_STATUSES,
    COMPATIBILITY_STATUSES,
    check_candidate,
    check_explicit_consistency,
)

__all__ = [
    "CHECK_INCOMPATIBLE",
    "CHECK_INSUFFICIENT_DATA",
    "CHECK_NOT_APPLICABLE",
    "CHECK_OK",
    "CHECK_REQUIRES_CHECK",
    "CHECK_STATUSES",
    "COMPATIBILITY_STATUSES",
    "check_candidate",
    "check_explicit_consistency",
]
