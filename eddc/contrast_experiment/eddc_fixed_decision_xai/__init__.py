"""Offline fixed-decision EDDC explanation experiment package."""

from .core import (
    METHOD_LIME,
    METHOD_NATIVE,
    METHOD_POSTHOC,
    RUNNER_VERSION,
    TRACK_LIME_SUPPLEMENT,
    TRACK_PRIMARY,
    build_plan,
    build_records,
    compute_metrics,
    summarize_plan,
    select_lime_supplement_records,
)

__all__ = [
    "METHOD_LIME",
    "METHOD_NATIVE",
    "METHOD_POSTHOC",
    "RUNNER_VERSION",
    "TRACK_LIME_SUPPLEMENT",
    "TRACK_PRIMARY",
    "build_plan",
    "build_records",
    "compute_metrics",
    "summarize_plan",
    "select_lime_supplement_records",
]
