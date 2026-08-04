"""Public runtime API for the best dual-head matcher.

Keep application code importing this small module.  Training, auditing and the
batch command remain implementation details in ``spatial_match_probabilities``.
"""

from spatial_match_probabilities import InferenceEngine, MaskInputs

__all__ = ["InferenceEngine", "MaskInputs"]
