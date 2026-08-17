"""AgentWeave BFCL model registration.

Kept in a small companion module on the integration branch so the adapter can be
validated without rewriting the large canonical model_config.py. Before an
upstream PR is finalized, this entry can be folded into model_config.py in the
same style as the other local-inference models.
"""

from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.local_inference.agentweave_hammer import (
    AgentWeaveHammerHandler,
)

AGENTWEAVE_MODEL_KEY = "AgentWeave-Hammer2.1-1.5B"

MODEL_CONFIG_MAPPING.setdefault(
    AGENTWEAVE_MODEL_KEY,
    ModelConfig(
        model_name="MadeAgents/Hammer2.1-1.5b",
        display_name="AgentWeave + Hammer2.1-1.5B (Prompt)",
        url="https://github.com/sauravsingla/agentweave",
        org="AgentWeave / MadeAgents",
        license="cc-by-nc-4.0",
        model_handler=AgentWeaveHammerHandler,
        input_price=None,
        output_price=None,
        is_fc_model=False,
        underscore_to_dot=False,
    ),
)
