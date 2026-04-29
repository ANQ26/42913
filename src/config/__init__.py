import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path

import torch


@dataclass
class BaseConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    num_workers: int = 4
    pin_memory: bool = True
    
    project_root: Path = Path(__file__).parent.parent.parent
    data_dir: Path = field(init=False)
    model_dir: Path = field(init=False)
    log_dir: Path = field(init=False)
    checkpoint_dir: Path = field(init=False)
    
    def __post_init__(self):
        self.data_dir = self.project_root / "data"
        self.model_dir = self.project_root / "models"
        self.log_dir = self.project_root / "logs"
        self.checkpoint_dir = self.project_root / "checkpoints"
        
        self._create_directories()
    
    def _create_directories(self):
        for dir_path in [self.data_dir, self.model_dir, self.log_dir, self.checkpoint_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    trajectory_min_length: int = 5
    trajectory_max_length: int = 100
    spatial_resolution: float = 0.001
    temporal_resolution: int = 300
    
    num_poi_categories: int = 10
    num_time_slots: int = 96
    num_weekdays: int = 7
    
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    batch_size: int = 32
    shuffle: bool = True
    drop_last: bool = False


@dataclass
class ModelConfig:
    embedding_dim: int = 128
    hidden_dim: int = 256
    latent_dim: int = 64
    num_heads: int = 4
    num_layers: int = 3
    
    dropout_rate: float = 0.1
    activation: str = "relu"
    normalization: str = "layer"
    
    use_attention: bool = True
    use_residual: bool = True
    use_gcn: bool = True


@dataclass
class GCNConfig:
    num_gcn_layers: int = 3
    gcn_hidden_dim: int = 128
    gcn_output_dim: int = 64
    
    spatial_gcn_type: str = "GCNConv"
    temporal_gcn_type: str = "GCNConv"
    
    use_spatial_attention: bool = True
    use_temporal_attention: bool = True
    use_spatiotemporal_fusion: bool = True


@dataclass
class RepresentationConfig:
    vae_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    vae_latent_dim: int = 64
    vae_beta: float = 1.0
    
    contrastive_temperature: float = 0.5
    contrastive_negative_samples: int = 64
    
    use_vae: bool = True
    use_contrastive: bool = True
    use_hybrid: bool = True


@dataclass
class RLConfig:
    gamma: float = 0.99
    tau: float = 0.005
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    
    batch_size: int = 64
    buffer_size: int = 100000
    min_buffer_size: int = 1000
    
    target_update_freq: int = 1000
    learning_starts: int = 1000
    
    exploration_fraction: float = 0.1
    exploration_initial_eps: float = 1.0
    exploration_final_eps: float = 0.05
    
    max_grad_norm: float = 0.5
    gradient_steps: int = 1
    
    use_prioritized_replay: bool = True
    prioritized_replay_alpha: float = 0.6
    prioritized_replay_beta0: float = 0.4
    prioritized_replay_beta_iters: int = 100000
    
    algorithm: str = "PPO"
    
    ppo_n_steps: int = 2048
    ppo_batch_size: int = 64
    ppo_n_epochs: int = 10
    ppo_gae_lambda: float = 0.95
    ppo_clip_range: float = 0.2
    ppo_ent_coef: float = 0.0
    ppo_vf_coef: float = 0.5
    
    sac_ent_coef: str = "auto"
    sac_target_entropy: str = "auto"
    sac_tau: float = 0.005
    
    dqn_double_q: bool = True
    dqn_dueling: bool = True
    dqn_noisy: bool = False
    dqn_prioritized: bool = True


@dataclass
class RecommendationConfig:
    num_recommendations: int = 5
    recommendation_types: List[str] = field(default_factory=lambda: [
        "travel", "local_service", "entertainment", "habit_formation"
    ])
    
    exploration_weight: float = 0.1
    diversity_weight: float = 0.1
    novelty_weight: float = 0.05
    
    use_multi_objective: bool = True
    use_context_aware: bool = True
    use_cold_start: bool = True
    
    cold_start_threshold: int = 10
    cold_start_strategy: str = "popularity"


@dataclass
class PrivacyConfig:
    use_differential_privacy: bool = True
    epsilon: float = 1.0
    delta: float = 1e-5
    noise_multiplier: float = 1.1
    max_grad_norm: float = 1.0
    
    use_federated_learning: bool = False
    federated_rounds: int = 100
    federated_clients_per_round: int = 10
    federated_local_epochs: int = 5
    federated_learning_rate: float = 0.01
    
    use_secure_aggregation: bool = False
    encryption_method: str = "paillier"
    key_size: int = 2048


@dataclass
class EdgeConfig:
    use_edge_inference: bool = True
    target_device: str = "cpu"
    
    use_quantization: bool = True
    quantization_type: str = "dynamic"
    quantization_dtype: str = "qint8"
    
    use_pruning: bool = True
    pruning_amount: float = 0.5
    pruning_iterations: int = 3
    
    use_knowledge_distillation: bool = False
    temperature: float = 3.0
    distillation_weight: float = 0.5


@dataclass
class TrainingConfig:
    num_epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    
    validation_freq: int = 1
    save_freq: int = 10
    log_freq: int = 10
    
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-4
    
    gradient_clip_val: float = 1.0
    use_gradient_checkpointing: bool = False
    
    use_mixed_precision: bool = False
    use_amp: bool = False
    
    optimizer: str = "Adam"
    scheduler: str = "ReduceLROnPlateau"
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5


@dataclass
class Settings:
    base: BaseConfig = field(default_factory=BaseConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    gcn: GCNConfig = field(default_factory=GCNConfig)
    representation: RepresentationConfig = field(default_factory=RepresentationConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    recommendation: RecommendationConfig = field(default_factory=RecommendationConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


settings = Settings()
