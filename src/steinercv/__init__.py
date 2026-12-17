"""Steiner nested cross-validation for scikit-learn.

The inner folds are unions of outer folds, chosen by a Steiner system, so one
inner fit serves several outer folds.
"""

from ._split import SteinerSplit
from ._systems import (
    SMALL_STEINER_SYSTEMS,
    affine_geometry,
    check_steiner_system,
    cyclic_steiner_system,
    design_summary,
    projective_geometry,
    steiner_system,
    steiner_triple_system,
)
from ._validation import nested_cross_val_predict, nested_cross_validate

__version__ = "0.1.0"

__all__ = [
    "SMALL_STEINER_SYSTEMS",
    "SteinerSplit",
    "affine_geometry",
    "check_steiner_system",
    "cyclic_steiner_system",
    "design_summary",
    "nested_cross_val_predict",
    "nested_cross_validate",
    "projective_geometry",
    "steiner_system",
    "steiner_triple_system",
]
