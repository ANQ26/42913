import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings
from src.data import TrajectoryDataset, DataLoader, TrajectoryProcessor
from src.models import (
    SpatioTemporalGCN,
    TemporalGCN,
    SpatialGCN,
    AttentionMechanism,
    LatentRepresentation,
    VariationalAutoencoder,
    ContrastiveLearning
)
from src.rl import (
    Environment,
    PPOAgent,
    SACAgent,
    DQNAgent,
    ReplayBuffer,
    PrioritizedReplayBuffer,
    BehaviorRecommendationEnv
)
from src.features import (
    FeatureExtractor,
    PreferenceModel,
    StateModel,
    BehaviorEncoder
)
from src.recommendation import (
    RecommendationEngine,
    ContextAwareRecommender,
    MultiObjectiveRecommender,
    ContentProvider
)
from src.edge import (
    EdgeInference,
    ModelQuantization,
    ModelPruning,
    KnowledgeDistillation
)
from src.privacy import (
    PrivacyEngineWrapper,
    DifferentialPrivacy,
    FederatedLearning,
    SecureAggregation
)
from src.utils import (
    Logger,
    Metrics,
    Visualizer,
    CheckpointManager,
    EarlyStopping
)


def generate_sample_trajectory_data(
    num_samples: int = 100,
    seq_length: int = 50,
    num_nodes: int = 20,
    feature_dim: int = 16
) -> tuple:
    np.random.seed(42)
    
    trajectories = []
    for _ in range(num_samples):
        trajectory = []
        current_lat = 39.9042 + np.random.randn() * 0.1
        current_lon = 116.4074 + np.random.randn() * 0.1
        
        for step in range(seq_length):
            lat_delta = np.random.randn() * 0.001
            lon_delta = np.random.randn() * 0.001
            
            current_lat += lat_delta
            current_lon += lon_delta
            
            timestamp = step * 300
            weekday = np.random.randint(0, 7)
            time_slot = (timestamp // 3600) % 24 * 4
            
            features = np.array([
                current_lat, current_lon,
                timestamp / 86400.0,
                weekday / 7.0,
                time_slot / 96.0,
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn(),
                np.random.randn()
            ])
            trajectory.append(features)
        
        trajectories.append(np.array(trajectory))
    
    adj_matrix = np.random.rand(num_nodes, num_nodes)
    adj_matrix = (adj_matrix + adj_matrix.T) / 2
    np.fill_diagonal(adj_matrix, 1.0)
    
    edge_index = np.array(np.where(adj_matrix > 0.3))
    
    return np.array(trajectories), edge_index, adj_matrix


def demo_spatio_temporal_gcn():
    print("\n" + "=" * 60)
    print("Demo 1: Spatio-Temporal Graph Convolutional Network")
    print("=" * 60)
    
    num_samples = 32
    seq_length = 20
    num_nodes = 10
    feature_dim = 16
    
    print(f"\nGenerating sample trajectory data...")
    trajectories, edge_index, adj_matrix = generate_sample_trajectory_data(
        num_samples, seq_length, num_nodes, feature_dim
    )
    
    print(f"  - Trajectories shape: {trajectories.shape}")
    print(f"  - Edge index shape: {edge_index.shape}")
    
    device = settings.base.device
    print(f"\nUsing device: {device}")
    
    model = SpatioTemporalGCN(
        input_dim=feature_dim,
        hidden_dim=64,
        output_dim=32,
        num_layers=2,
        dropout_rate=0.1,
        use_attention=True,
        use_spatiotemporal_fusion=True
    ).to(device)
    
    print(f"\nModel architecture:")
    print(f"  - Input dimension: {feature_dim}")
    print(f"  - Hidden dimension: 64")
    print(f"  - Output dimension: 32")
    print(f"  - Number of GCN layers: 2")
    print(f"  - Attention enabled: Yes")
    print(f"  - Spatio-temporal fusion: Yes")
    
    x = torch.FloatTensor(trajectories).to(device)
    x = x.unsqueeze(2).expand(-1, -1, num_nodes, -1)
    edge_index = torch.LongTensor(edge_index).to(device)
    
    print(f"\nRunning forward pass...")
    with torch.no_grad():
        output, spatial_embeddings = model(x, edge_index)
    
    print(f"  - Output shape: {output.shape}")
    print(f"  - Spatial embeddings shape: {spatial_embeddings.shape}")
    print(f"\n✓ Spatio-temporal GCN demo completed successfully!")
    
    return model


def demo_latent_representation():
    print("\n" + "=" * 60)
    print("Demo 2: Latent Representation Learning (VAE + Contrastive)")
    print("=" * 60)
    
    device = settings.base.device
    input_dim = 128
    latent_dim = 64
    
    print(f"\nCreating LatentRepresentation model...")
    print(f"  - Input dimension: {input_dim}")
    print(f"  - Latent dimension: {latent_dim}")
    print(f"  - VAE enabled: Yes")
    print(f"  - Contrastive learning enabled: Yes")
    
    model = LatentRepresentation(
        input_dim=input_dim,
        latent_dim=latent_dim,
        hidden_dims=[256, 128],
        use_vae=True,
        use_contrastive=True,
        vae_beta=1.0,
        contrastive_temperature=0.5,
        dropout_rate=0.1
    ).to(device)
    
    batch_size = 32
    x = torch.randn(batch_size, input_dim).to(device)
    x_augmented = x + torch.randn_like(x) * 0.1
    
    print(f"\nRunning forward pass with augmented data...")
    outputs = model(x, x_augmented)
    
    print(f"\nModel outputs:")
    for key, value in outputs.items():
        print(f"  - {key}: shape = {value.shape}")
    
    print(f"\nComputing training loss...")
    losses = model.compute_loss(outputs, x, x_augmented)
    
    print(f"\nLoss components:")
    for key, value in losses.items():
        print(f"  - {key}: {value.item():.4f}")
    
    print(f"\n✓ Latent representation learning demo completed successfully!")
    
    return model


def demo_reinforcement_learning():
    print("\n" + "=" * 60)
    print("Demo 3: Deep Reinforcement Learning (PPO + SAC)")
    print("=" * 60)
    
    device = settings.base.device
    state_dim = 128
    action_dim = 20
    
    print(f"\nCreating BehaviorRecommendationEnv environment...")
    print(f"  - State dimension: {state_dim}")
    print(f"  - Action dimension: {action_dim}")
    print(f"  - Max steps per episode: 100")
    print(f"  - Number of recommendations per step: 5")
    
    env = BehaviorRecommendationEnv(
        state_dim=state_dim,
        action_dim=action_dim,
        num_recommendations=5,
        max_steps=100,
        device=device
    )
    
    print(f"\nCreating PPO Agent...")
    ppo_agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        device=device,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        n_epochs=10,
        continuous=False
    )
    
    print(f"  - Learning rate: 3e-4")
    print(f"  - Gamma: 0.99")
    print(f"  - GAE lambda: 0.95")
    print(f"  - Clip range: 0.2")
    print(f"  - Number of epochs: 10")
    
    print(f"\nRunning sample PPO training episode...")
    
    state = env.reset()
    episode_reward = 0
    episode_steps = 0
    done = False
    
    while not done and episode_steps < 5:
        action, log_prob, value = ppo_agent.select_action(state)
        
        next_state, reward, done, info = env.step(action)
        
        episode_reward += reward
        episode_steps += 1
        
        state = next_state
        
        print(f"  Step {episode_steps}: Action = {action.argmax().item()}, Reward = {reward:.4f}")
    
    print(f"\nEpisode summary:")
    print(f"  - Total steps: {episode_steps}")
    print(f"  - Total reward: {episode_reward:.4f}")
    print(f"  - Done: {done}")
    
    print(f"\nCreating SAC Agent (for continuous action spaces)...")
    sac_agent = SACAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        device=device,
        learning_rate=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        autotune_alpha=True
    )
    
    print(f"  - Learning rate: 3e-4")
    print(f"  - Gamma: 0.99")
    print(f"  - Tau: 0.005")
    print(f"  - Initial alpha: 0.2")
    print(f"  - Auto-tune alpha: Yes")
    
    print(f"\nCreating Prioritized Replay Buffer...")
    replay_buffer = PrioritizedReplayBuffer(
        capacity=10000,
        alpha=0.6,
        beta=0.4,
        device=device
    )
    
    print(f"  - Capacity: 10,000")
    print(f"  - Alpha (priority exponent): 0.6")
    print(f"  - Beta (importance sampling): 0.4")
    print(f"\n✓ Reinforcement learning demo completed successfully!")
    
    return ppo_agent, sac_agent, env


def demo_recommendation_system():
    print("\n" + "=" * 60)
    print("Demo 4: Adaptive Recommendation System")
    print("=" * 60)
    
    device = settings.base.device
    user_dim = 128
    item_dim = 128
    context_dim = 128
    
    print(f"\nCreating ContentProvider...")
    print(f"  - Number of items: 1000")
    print(f"  - Feature dimension: 128")
    print(f"  - Number of categories: 10")
    print(f"  - Recommendation types: travel, local_service, entertainment, habit_formation")
    
    content_provider = ContentProvider(
        num_items=1000,
        feature_dim=item_dim,
        num_categories=10
    )
    
    print(f"\nCreating ContextAwareRecommender...")
    context_aware_recommender = ContextAwareRecommender(
        user_dim=user_dim,
        item_dim=item_dim,
        context_dim=context_dim,
        hidden_dim=256,
        dropout_rate=0.1
    ).to(device)
    
    print(f"\nCreating MultiObjectiveRecommender...")
    multi_objective_recommender = MultiObjectiveRecommender(
        embedding_dim=128,
        hidden_dim=256,
        num_objectives=4
    ).to(device)
    
    print(f"  - Objectives: relevance, diversity, novelty, engagement")
    
    print(f"\nCreating RecommendationEngine...")
    recommendation_engine = RecommendationEngine(
        user_dim=user_dim,
        item_dim=item_dim,
        context_dim=context_dim,
        hidden_dim=256,
        num_recommendations=5,
        exploration_weight=0.1,
        diversity_weight=0.1,
        novelty_weight=0.05,
        device=device
    )
    
    print(f"  - Number of recommendations: 5")
    print(f"  - Exploration weight: 0.1")
    print(f"  - Diversity weight: 0.1")
    print(f"  - Novelty weight: 0.05")
    
    print(f"\nGenerating sample user preference and state...")
    user_preference = torch.randn(user_dim).to(device)
    user_state = torch.randn(context_dim).to(device)
    
    print(f"\nGenerating recommendations...")
    recommendations = recommendation_engine.recommend(
        user_preference=user_preference,
        user_state=user_state,
        content_provider=content_provider,
        num_recommendations=5,
        include_exploration=True
    )
    
    print(f"\nGenerated Recommendations:")
    for i, rec in enumerate(recommendations):
        print(f"  Recommendation {i + 1}:")
        print(f"    - ID: {rec.id}")
        print(f"    - Type: {rec.type}")
        print(f"    - Score: {rec.score:.4f}")
        print(f"    - Relevance: {rec.relevance:.4f}")
        print(f"    - Novelty: {rec.novelty:.4f}")
        print(f"    - Diversity: {rec.diversity:.4f}")
    
    print(f"\nScoring items with context-aware recommender...")
    num_candidates = 10
    candidate_ids = content_provider.sample_items(num_candidates)
    candidate_features = content_provider.get_item_features(torch.tensor(candidate_ids))
    
    with torch.no_grad():
        scores = context_aware_recommender.score_items(
            user_preference.unsqueeze(0),
            candidate_features,
            user_state.unsqueeze(0)
        )
    
    print(f"\nContext-aware scores:")
    for i, (item_id, score) in enumerate(zip(candidate_ids, scores.squeeze().tolist())):
        print(f"  - Item {item_id}: {score:.4f}")
    
    print(f"\n✓ Recommendation system demo completed successfully!")
    
    return recommendation_engine, content_provider


def demo_edge_inference():
    print("\n" + "=" * 60)
    print("Demo 5: Edge Intelligent Inference")
    print("=" * 60)
    
    device = settings.base.device
    input_dim = 128
    hidden_dim = 256
    output_dim = 64
    
    print(f"\nCreating sample model...")
    sample_model = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim)
    ).to(device)
    
    print(f"  - Input: {input_dim}")
    print(f"  - Hidden: {hidden_dim}")
    print(f"  - Output: {output_dim}")
    
    print(f"\nCreating EdgeInference optimizer...")
    edge_inference = EdgeInference(
        target_device="cpu",
        use_quantization=True,
        use_pruning=True,
        use_distillation=False,
        device=device
    )
    
    print(f"  - Target device: CPU")
    print(f"  - Quantization enabled: Yes")
    print(f"  - Pruning enabled: Yes")
    print(f"  - Knowledge distillation: No")
    
    print(f"\nGenerating calibration data...")
    calibration_data = torch.randn(100, input_dim)
    
    print(f"\nOptimizing model for edge inference...")
    print(f"  - Pruning amount: 50%")
    print(f"  - Quantization type: Dynamic")
    
    optimized_model = edge_inference.optimize(
        model=sample_model,
        calibration_data=calibration_data,
        quantization_type="dynamic",
        pruning_amount=0.5
    )
    
    print(f"\nRunning inference comparison...")
    
    test_input = torch.randn(32, input_dim)
    
    with torch.no_grad():
        original_output = edge_inference.infer(test_input, use_optimized=False)
        optimized_output = edge_inference.infer(test_input, use_optimized=True)
    
    output_diff = torch.norm(original_output - optimized_output).item()
    print(f"\nInference results:")
    print(f"  - Original output shape: {original_output.shape}")
    print(f"  - Optimized output shape: {optimized_output.shape}")
    print(f"  - Output difference (norm): {output_diff:.6f}")
    
    stats = edge_inference.get_optimization_stats()
    print(f"\nOptimization statistics:")
    for key, value in stats.items():
        print(f"  - {key}: {value}")
    
    print(f"\n✓ Edge inference optimization demo completed successfully!")
    
    return edge_inference


def demo_privacy_protection():
    print("\n" + "=" * 60)
    print("Demo 6: Privacy Protection (Differential Privacy)")
    print("=" * 60)
    
    device = settings.base.device
    input_dim = 128
    output_dim = 64
    
    print(f"\nCreating sample model and optimizer...")
    model = nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.ReLU(),
        nn.Linear(256, output_dim)
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=3e-4)
    
    print(f"\nCreating PrivacyEngineWrapper...")
    privacy_engine = PrivacyEngineWrapper(
        use_differential_privacy=True,
        use_federated_learning=False,
        use_secure_aggregation=False,
        dp_epsilon=1.0,
        dp_delta=1e-5,
        dp_noise_multiplier=1.1,
        device=device
    )
    
    print(f"  - Differential privacy: Enabled")
    print(f"  - Epsilon: 1.0")
    print(f"  - Delta: 1e-5")
    print(f"  - Noise multiplier: 1.1")
    
    sample_rate = 0.01
    print(f"\nMaking model private with sample rate: {sample_rate}")
    
    private_model, private_optimizer = privacy_engine.make_private_optimizer(
        model=model,
        optimizer=optimizer,
        sample_rate=sample_rate
    )
    
    print(f"\nRunning private training step...")
    
    batch_size = 32
    x = torch.randn(batch_size, input_dim).to(device)
    y = torch.randn(batch_size, output_dim).to(device)
    
    private_optimizer.zero_grad()
    outputs = private_model(x)
    loss = F.mse_loss(outputs, y)
    loss.backward()
    private_optimizer.step()
    
    print(f"  - Loss: {loss.item():.4f}")
    
    steps = 1000
    print(f"\nCalculating privacy spent after {steps} steps...")
    
    epsilon_spent, best_alpha = privacy_engine.get_privacy_spent(
        steps=steps,
        sample_rate=sample_rate
    )
    
    print(f"  - Privacy spent (ε): {epsilon_spent:.4f}")
    print(f"  - Best alpha: {best_alpha}")
    
    print(f"\nNote: Lower epsilon means better privacy protection.")
    print(f"      Typical values: ε < 1 (strong), 1 < ε < 10 (moderate)")
    
    print(f"\n✓ Privacy protection demo completed successfully!")
    
    return privacy_engine


def demo_feature_modeling():
    print("\n" + "=" * 60)
    print("Demo 7: Preference and State Feature Modeling")
    print("=" * 60)
    
    device = settings.base.device
    
    print(f"\nCreating FeatureExtractor...")
    feature_extractor = FeatureExtractor(
        spatial_input_dim=16,
        temporal_input_dim=16,
        behavior_input_dim=32,
        hidden_dim=256,
        output_dim=128,
        dropout_rate=0.1
    ).to(device)
    
    print(f"  - Spatial input: 16")
    print(f"  - Temporal input: 16")
    print(f"  - Behavior input: 32")
    print(f"  - Output: 128")
    
    print(f"\nCreating PreferenceModel...")
    preference_model = PreferenceModel(
        input_dim=128,
        hidden_dim=256,
        preference_dim=64,
        num_preference_factors=8,
        dropout_rate=0.1
    ).to(device)
    
    print(f"  - Input: 128")
    print(f"  - Preference dimension: 64")
    print(f"  - Number of preference factors: 8")
    
    print(f"\nCreating StateModel...")
    state_model = StateModel(
        input_dim=128,
        hidden_dim=256,
        state_dim=64,
        num_state_components=5,
        dropout_rate=0.1
    ).to(device)
    
    print(f"  - Input: 128")
    print(f"  - State dimension: 64")
    print(f"  - Number of state components: 5")
    
    print(f"\nCreating BehaviorEncoder...")
    behavior_encoder = BehaviorEncoder(
        input_dim=16,
        hidden_dim=128,
        output_dim=64,
        num_layers=2,
        dropout_rate=0.1,
        use_gru=True
    ).to(device)
    
    print(f"  - Input: 16")
    print(f"  - Hidden: 128")
    print(f"  - Output: 64")
    print(f"  - GRU encoder: Yes")
    
    print(f"\nRunning feature extraction...")
    
    batch_size = 32
    spatial_features = torch.randn(batch_size, 16).to(device)
    temporal_features = torch.randn(batch_size, 16).to(device)
    behavior_features = torch.randn(batch_size, 32).to(device)
    
    with torch.no_grad():
        fused_features = feature_extractor(
            spatial_features,
            temporal_features,
            behavior_features
        )
    
    print(f"  - Fused features shape: {fused_features.shape}")
    
    print(f"\nModeling user preference...")
    previous_preference = torch.randn(batch_size, 64).to(device)
    
    with torch.no_grad():
        preference, factor_attention = preference_model(
            fused_features,
            previous_preference
        )
    
    print(f"  - Preference shape: {preference.shape}")
    print(f"  - Factor attention shape: {factor_attention.shape}")
    
    print(f"\nModeling user state...")
    previous_state = torch.randn(batch_size, 64).to(device)
    
    with torch.no_grad():
        state, component_attention = state_model(
            fused_features,
            previous_state
        )
    
    print(f"  - State shape: {state.shape}")
    print(f"  - Component attention shape: {component_attention.shape}")
    
    print(f"\nComputing preference similarity...")
    preference1 = torch.randn(64).to(device)
    preference2 = torch.randn(64).to(device)
    
    similarity = preference_model.compute_preference_similarity(preference1, preference2)
    print(f"  - Cosine similarity: {similarity.item():.4f}")
    
    print(f"\nComputing state distance...")
    state1 = torch.randn(64).to(device)
    state2 = torch.randn(64).to(device)
    
    distance = state_model.compute_state_distance(state1, state2)
    print(f"  - Euclidean distance: {distance.item():.4f}")
    
    print(f"\n✓ Feature modeling demo completed successfully!")
    
    return feature_extractor, preference_model, state_model, behavior_encoder


def run_all_demos():
    print("\n" + "=" * 60)
    print("Behavior Intelligence System - Comprehensive Demo")
    print("=" * 60)
    print(f"\nProject Version: 1.0.0")
    print(f"Using Device: {settings.base.device}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"\nThis demo showcases the complete behavior intelligence system")
    print(f"with spatio-temporal modeling, reinforcement learning,")
    print(f"recommendation systems, edge optimization, and privacy protection.")
    
    demos = [
        ("Spatio-Temporal GCN", demo_spatio_temporal_gcn),
        ("Latent Representation Learning", demo_latent_representation),
        ("Reinforcement Learning", demo_reinforcement_learning),
        ("Recommendation System", demo_recommendation_system),
        ("Edge Inference Optimization", demo_edge_inference),
        ("Privacy Protection", demo_privacy_protection),
        ("Feature Modeling", demo_feature_modeling)
    ]
    
    results = {}
    for name, demo_fn in demos:
        try:
            print(f"\n{'='*60}")
            print(f"Starting: {name}")
            print(f"{'='*60}")
            result = demo_fn()
            results[name] = ("SUCCESS", result)
        except Exception as e:
            print(f"\n✗ Error in {name}: {e}")
            import traceback
            traceback.print_exc()
            results[name] = ("FAILED", str(e))
    
    print("\n" + "=" * 60)
    print("Demo Summary")
    print("=" * 60)
    for name, (status, _) in results.items():
        icon = "✓" if status == "SUCCESS" else "✗"
        print(f"  {icon} {name}: {status}")
    
    print("\n" + "=" * 60)
    print("System Architecture Summary")
    print("=" * 60)
    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │                    Behavior Intelligence System                   │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │                    Data Layer                             │    │
    │  │  - TrajectoryDataset                                      │    │
    │  │  - TrajectoryProcessor                                    │    │
    │  │  - DataLoader                                             │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Spatio-Temporal Modeling                    │    │
    │  │  - SpatialGCN (Spatial Graph Convolution)               │    │
    │  │  - TemporalGCN (Temporal Modeling)                      │    │
    │  │  - SpatioTemporalGCN (Joint Modeling)                   │    │
    │  │  - AttentionMechanism                                    │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Latent Representation                        │    │
    │  │  - VariationalAutoencoder (VAE)                         │    │
    │  │  - ContrastiveLearning (SimCLR-style)                   │    │
    │  │  - LatentRepresentation (Hybrid VAE+Contrastive)       │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Feature Modeling                             │    │
    │  │  - BehaviorEncoder (GRU-based sequence encoder)         │    │
    │  │  - FeatureExtractor (Multi-modal fusion)                │    │
    │  │  - PreferenceModel (Dynamic user preference)            │    │
    │  │  - StateModel (Contextual state representation)         │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Deep Reinforcement Learning                 │    │
    │  │  - DQNAgent (Deep Q-Network with Double/Dueling)       │    │
    │  │  - PPOAgent (Proximal Policy Optimization)             │    │
    │  │  - SACAgent (Soft Actor-Critic)                         │    │
    │  │  - ReplayBuffer / PrioritizedReplayBuffer               │    │
    │  │  - BehaviorRecommendationEnv                             │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Recommendation System                        │    │
    │  │  - ContentProvider (Item catalog management)             │    │
    │  │  - ContextAwareRecommender (Context-aware ranking)      │    │
    │  │  - MultiObjectiveRecommender (Relevance/Diversity/...)  │    │
    │  │  - RecommendationEngine (Orchestration)                 │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Edge Intelligence                            │    │
    │  │  - ModelQuantization (Dynamic/Static/QAT)               │    │
    │  │  - ModelPruning (Structured/Unstructured)               │    │
    │  │  - KnowledgeDistillation (Teacher-Student)              │    │
    │  │  - EdgeInference (End-to-end optimization)              │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Privacy Protection                           │    │
    │  │  - DifferentialPrivacy (DP-SGD)                         │    │
    │  │  - FederatedLearning (Client-server training)           │    │
    │  │  - SecureAggregation (Encrypted aggregation)            │    │
    │  │  - PrivacyEngineWrapper (Unified interface)             │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                              ↓                                      │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │              Utilities                                    │    │
    │  │  - Logger (Logging + TensorBoard)                        │    │
    │  │  - Metrics (Training metrics tracking)                   │    │
    │  │  - Visualizer (Plotting utilities)                       │    │
    │  │  - CheckpointManager (Model saving/loading)             │    │
    │  │  - EarlyStopping (Training control)                      │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────┘
    
    Key Technologies:
    - Spatio-Temporal Graph Convolutional Networks (ST-GCN)
    - Variational Autoencoders (VAE)
    - Contrastive Learning
    - Proximal Policy Optimization (PPO)
    - Soft Actor-Critic (SAC)
    - Deep Q-Networks (DQN)
    - Model Quantization & Pruning
    - Differential Privacy (DP-SGD)
    - Federated Learning
    - Secure Aggregation
    
    Output Services:
    - Personalized Travel Planning
    - Local Service Recommendations
    - Entertainment Content Discovery
    - Habit Formation Suggestions
    """)
    
    print("\n" + "=" * 60)
    print("Next Steps")
    print("=" * 60)
    print("""
    1. Install dependencies:
       pip install -r requirements.txt
    
    2. Explore individual modules:
       - src/data/ - Data processing
       - src/models/ - Spatio-temporal modeling
       - src/rl/ - Reinforcement learning
       - src/recommendation/ - Recommendation system
       - src/edge/ - Edge optimization
       - src/privacy/ - Privacy protection
    
    3. Run training scripts (to be implemented):
       - train_stgcn.py - Train spatio-temporal model
       - train_rl.py - Train reinforcement learning agent
       - train_recommender.py - Train recommendation model
    
    4. Configure via src/config/__init__.py
    """)
    
    print("\n✓ All demos completed!")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    run_all_demos()
