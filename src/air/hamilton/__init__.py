"""HAMILTON: deterministic ranker inside the controller's mask; Qwen3 writes explanations asynchronously.

Imports only ``air.contracts`` from the rest of the package. Never imports ``air.safety``.
"""

from air.hamilton.agent import Hamilton, HamiltonOutput
from air.hamilton.config import SCRIPT_STEPS, HamiltonConfig, load_config
from air.hamilton.explain import Explainer, Explanation, ExplanationContext, build_context, template_explanation
from air.hamilton.ranker import Features, Ranking, extract_features, rank

__all__ = [
    "SCRIPT_STEPS", "Explainer", "Explanation", "ExplanationContext", "Features", "Hamilton",
    "HamiltonConfig", "HamiltonOutput", "Ranking", "build_context", "extract_features", "load_config",
    "rank", "template_explanation",
]
