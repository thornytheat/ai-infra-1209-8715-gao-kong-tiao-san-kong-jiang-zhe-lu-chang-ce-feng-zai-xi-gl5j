"""Landing pad calibrated scoring, shifted LogSumExp/Softmax, and OOD rejection subpackage."""

from .contracts import (
    CLASS_LABELS,
    CalibratedPadScore,
    CompiledScoringWeights,
    MatchRankerError,
    RankedMatchBatch,
)
from .service import (
    LandingMatchRankerService,
    free_energy_score,
    invalidate_cache,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "CLASS_LABELS",
    "CalibratedPadScore",
    "CompiledScoringWeights",
    "LandingMatchRankerService",
    "MatchRankerError",
    "RankedMatchBatch",
    "free_energy_score",
    "invalidate_cache",
    "shifted_logsumexp",
    "shifted_softmax",
]
