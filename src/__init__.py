from .config import settings
from .data import TrajectoryDataset, DataLoader, TrajectoryProcessor
from .models import (
    SpatioTemporalGCN,
    TemporalGCN,
    SpatialGCN,
    AttentionMechanism,
    LatentRepresentation,
    VariationalAutoencoder,
    ContrastiveLearning
)
from .rl import (
    Environment,
    Agent,
    DQNAgent,
    PPOAgent,
    SACAgent,
    ReplayBuffer,
    PrioritizedReplayBuffer
)
from .recommendation import (
    RecommendationEngine,
    ContextAwareRecommender,
    MultiObjectiveRecommender,
    ContentProvider
)
from .privacy import (
    PrivacyEngine,
    DifferentialPrivacy,
    FederatedLearning,
    SecureAggregation
)
from .edge import (
    EdgeInference,
    ModelQuantization,
    ModelPruning,
    KnowledgeDistillation
)
from .features import (
    FeatureExtractor,
    PreferenceModel,
    StateModel,
    BehaviorEncoder
)
from .utils import (
    Logger,
    Metrics,
    Visualizer,
    CheckpointManager,
    EarlyStopping
)

__version__ = "1.0.0"
__author__ = "Behavior Intelligence Team"
__all__ = [
    "settings",
    "TrajectoryDataset",
    "DataLoader",
    "TrajectoryProcessor",
    "SpatioTemporalGCN",
    "TemporalGCN",
    "SpatialGCN",
    "AttentionMechanism",
    "LatentRepresentation",
    "VariationalAutoencoder",
    "ContrastiveLearning",
    "Environment",
    "Agent",
    "DQNAgent",
    "PPOAgent",
    "SACAgent",
    "ReplayBuffer",
    "PrioritizedReplayBuffer",
    "RecommendationEngine",
    "ContextAwareRecommender",
    "MultiObjectiveRecommender",
    "ContentProvider",
    "PrivacyEngine",
    "DifferentialPrivacy",
    "FederatedLearning",
    "SecureAggregation",
    "EdgeInference",
    "ModelQuantization",
    "ModelPruning",
    "KnowledgeDistillation",
    "FeatureExtractor",
    "PreferenceModel",
    "StateModel",
    "BehaviorEncoder",
    "Logger",
    "Metrics",
    "Visualizer",
    "CheckpointManager",
    "EarlyStopping"
]
