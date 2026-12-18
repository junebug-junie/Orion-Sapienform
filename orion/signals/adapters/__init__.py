"""
All signal adapters, exported from one place.

``ADAPTERS`` is the list the retired gateway process used. The roster does not
start that process. ``services/orion-signal-gateway/app/processor.py`` still
imports this list, and the adapter tests import the modules directly. The
package stays so those tests keep running.
"""
from .cortex_gateway import CortexGatewayAdapter
from .cortex_orch import CortexOrchAdapter
from .hub import HubAdapter
from .persistence_writers import RdfWriterAdapter, SqlWriterAdapter, VectorWriterAdapter
from .rpc_health import RpcHealthAdapter
from .biometrics import BiometricsAdapter
from .collapse_mirror import CollapseMirrorAdapter
from .equilibrium import EquilibriumAdapter
from .recall import RecallAdapter
from .spark import SparkAdapter
from .autonomy import AutonomyAdapter
from .world_pulse import WorldPulseAdapter
from .social_memory import SocialMemoryAdapter
from .social_room_bridge import SocialRoomBridgeAdapter
from .vision import VisionAdapter
from .dream import DreamAdapter
from .state_journaler import StateJournalerAdapter
from .topic_foundry import TopicFoundryAdapter
from .concept_induction import ConceptInductionAdapter
from .journaler import JournalerAdapter
from .power_guard import PowerGuardAdapter

from orion.signals.adapters.base import OrionSignalAdapter
from typing import List

ADAPTERS: List[OrionSignalAdapter] = [
    CortexGatewayAdapter(),
    CortexOrchAdapter(),
    HubAdapter(),
    BiometricsAdapter(),
    CollapseMirrorAdapter(),
    EquilibriumAdapter(),
    RecallAdapter(),
    SparkAdapter(),
    AutonomyAdapter(),
    WorldPulseAdapter(),
    SocialMemoryAdapter(),
    SocialRoomBridgeAdapter(),
    VisionAdapter(),
    DreamAdapter(),
    StateJournalerAdapter(),
    TopicFoundryAdapter(),
    ConceptInductionAdapter(),
    JournalerAdapter(),
    PowerGuardAdapter(),
    SqlWriterAdapter(),
    RdfWriterAdapter(),
    VectorWriterAdapter(),
    RpcHealthAdapter(),
]

__all__ = [
    "CortexGatewayAdapter",
    "CortexOrchAdapter",
    "HubAdapter",
    "SqlWriterAdapter",
    "RdfWriterAdapter",
    "VectorWriterAdapter",
    "RpcHealthAdapter",
    "BiometricsAdapter",
    "CollapseMirrorAdapter",
    "EquilibriumAdapter",
    "RecallAdapter",
    "SparkAdapter",
    "AutonomyAdapter",
    "WorldPulseAdapter",
    "SocialMemoryAdapter",
    "SocialRoomBridgeAdapter",
    "VisionAdapter",
    "DreamAdapter",
    "StateJournalerAdapter",
    "TopicFoundryAdapter",
    "ConceptInductionAdapter",
    "JournalerAdapter",
    "PowerGuardAdapter",
    "ADAPTERS",
]
