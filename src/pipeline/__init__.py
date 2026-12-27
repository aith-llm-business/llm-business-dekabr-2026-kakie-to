"""Новый пайплайн подбора checkpoint-3.1 (версия профиля v2)."""

from .config import MAX_RESULTS, PROFILE_VERSION, RESERVE_RUB
from .criteria import CRITERIA_NAMES, CRITERIA_VALUES, compute_criteria, evaluate_scenario
from .offer import build_offer, build_variant_summary
from .profile import ExtractionError, extract_profile, parse_response_text, validate_profile
from .recommendation import (
    RecommendationError,
    parse_recommendation_text,
    validate_recommendation_against_result,
)
from .retrieval import retrieve
from .runner import PipelineTrace, build_recommendation_context, run_pipeline
from .scenarios import load_scenarios_v2, validate_scenarios_v2

__all__ = [
    "CRITERIA_NAMES",
    "CRITERIA_VALUES",
    "ExtractionError",
    "MAX_RESULTS",
    "PROFILE_VERSION",
    "PipelineTrace",
    "RESERVE_RUB",
    "RecommendationError",
    "build_offer",
    "build_recommendation_context",
    "build_variant_summary",
    "compute_criteria",
    "evaluate_scenario",
    "extract_profile",
    "load_scenarios_v2",
    "parse_recommendation_text",
    "parse_response_text",
    "retrieve",
    "run_pipeline",
    "validate_profile",
    "validate_recommendation_against_result",
    "validate_scenarios_v2",
]
