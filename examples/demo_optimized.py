import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
from pathlib import Path
import time

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import settings
from src.data import TrajectoryDataset, DataLoader, TrajectoryProcessor
from src.models import (
    SpatioTemporalGCN,
    LatentRepresentation
)
from src.rl import (
    PPOAgent,
    ReplayBuffer,
    BehaviorRecommendationEnv
)
from src.features import (
    FeatureExtractor,
    PreferenceModel,
    StateModel
)
from src.recommendation import (
    RecommendationEngine,
    ContentProvider,
    DiversifiedReranker,
    UserProfile,
    RecommendationItem
)
from src.edge import (
    EdgeInference,
    EdgeInferenceEngine,
    FeatureEncryptor,
    FeatureEncryptionConfig,
    LocalInferenceCache,
    ModelCompressor
)
from src.privacy import (
    PrivacyEngineWrapper,
    DifferentialPrivacy
)


def demo_optimized_sampling():
    print("\n" + "=" * 60)
    print("Demo 1: Optimized Sampling with Error Fixes")
    print("=" * 60)
    
    device = settings.base.device
    
    print("\nCreating ContentProvider with 1000 items...")
    content_provider = ContentProvider(
        num_items=1000,
        feature_dim=128,
        num_categories=10,
        device=device
    )
    
    print("\nTesting basic sampling...")
    samples = content_provider.sample_items(10)
    print(f"  - Sampled 10 items: {samples}")
    
    print("\nTesting type-specific sampling...")
    travel_samples = content_provider.sample_items(5, item_type="travel")
    print(f"  - Sampled 5 travel items: {travel_samples}")
    
    print("\nTesting sampling with exclusion...")
    exclude_ids = samples[:3]
    samples_with_exclusion = content_provider.sample_items(
        10,
        exclude_item_ids=exclude_ids
    )
    print(f"  - Excluded IDs: {exclude_ids}")
    print(f"  - Sampled IDs: {samples_with_exclusion}")
    print(f"  - No overlap: {set(exclude_ids) & set(samples_with_exclusion) == set()}")
    
    print("\nTesting edge case: requesting more items than available...")
    travel_items = content_provider.sample_items(1000, item_type="travel")
    print(f"  - Travel items available: {len(travel_items)}")
    
    print("\n✓ Sampling optimization demo completed!")
    
    return content_provider


def demo_optimized_diversity_calculation():
    print("\n" + "=" * 60)
    print("Demo 2: Optimized Diversity Calculation")
    print("=" * 60)
    
    device = settings.base.device
    
    print("\nGenerating test features for diversity calculation...")
    
    test_sizes = [100, 500, 1000, 2000]
    
    for num_items in test_sizes:
        item_features = torch.randn(num_items, 128, device=device)
        
        rec_engine = RecommendationEngine(
            user_dim=128,
            item_dim=128,
            context_dim=128,
            device=device
        )
        
        print(f"\n  Testing with {num_items} items:")
        
        start_time = time.time()
        diversity_scores = rec_engine._compute_diversity_scores_vectorized(
            item_features,
            use_memory_efficient=True,
            chunk_size=100
        )
        vectorized_time = time.time() - start_time
        
        print(f"    - Vectorized (memory-efficient): {vectorized_time:.4f}s")
        print(f"    - Score range: [{diversity_scores.min():.4f}, {diversity_scores.max():.4f}]")
        
        if num_items > 500:
            start_time = time.time()
            approx_scores = rec_engine._compute_diversity_scores_approximate(
                F.normalize(item_features, dim=-1),
                num_samples=50
            )
            approx_time = time.time() - start_time
            
            print(f"    - Approximate: {approx_time:.4f}s")
            print(f"    - Approx range: [{approx_scores.min():.4f}, {approx_scores.max():.4f}]")
    
    print("\nTesting intra-list diversity...")
    selected_features = torch.randn(5, 128, device=device)
    intra_list_div = rec_engine._compute_intra_list_diversity(selected_features)
    print(f"  - Intra-list diversity for 5 items: {intra_list_div:.4f}")
    
    print("\n✓ Diversity calculation optimization demo completed!")


def demo_enhanced_user_history():
    print("\n" + "=" * 60)
    print("Demo 3: Enhanced User History Statistics")
    print("=" * 60)
    
    device = settings.base.device
    
    print("\nCreating RecommendationEngine...")
    rec_engine = RecommendationEngine(
        user_dim=128,
        item_dim=128,
        context_dim=128,
        device=device,
        use_rl_adaptive_weights=True
    )
    
    content_provider = ContentProvider(
        num_items=1000,
        feature_dim=128,
        device=device
    )
    
    print("\nSimulating user interactions...")
    user_id = 123
    
    for i in range(30):
        item_id = np.random.randint(0, 1000)
        reward = np.random.uniform(0.3, 1.0)
        
        rec_engine.update_history(
            user_id=user_id,
            item_id=item_id,
            reward=reward,
            content_provider=content_provider
        )
    
    print(f"  - Simulated {30} interactions for user {user_id}")
    
    print("\nGetting basic user profile...")
    profile = rec_engine.get_user_profile(user_id)
    print(f"  - User ID: {profile.user_id}")
    print(f"  - History length: {profile.history_length}")
    print(f"  - Average reward: {profile.average_reward:.4f}")
    print(f"  - Cold start: {profile.cold_start}")
    print(f"  - Preference diversity: {profile.preference_diversity:.4f}")
    print(f"  - Engagement score: {profile.engagement_score:.4f}")
    
    print("\nGetting DETAILED user statistics...")
    detailed_stats = rec_engine.get_detailed_user_stats(user_id)
    
    print(f"\n  Reward Statistics:")
    for key, value in detailed_stats['reward_stats'].items():
        if isinstance(value, (int, float)):
            print(f"    - {key}: {value:.4f}")
        else:
            print(f"    - {key}: {value}")
    
    print(f"\n  Type Statistics: {detailed_stats['type_stats']}")
    print(f"  Type Distribution: {detailed_stats.get('type_distribution', {})}")
    
    session_stats = detailed_stats['session_stats']
    print(f"\n  Session Statistics:")
    print(f"    - Number of sessions: {session_stats['num_sessions']}")
    print(f"    - Average session length: {session_stats['avg_session_length']:.1f}")
    print(f"    - Interaction pattern: {session_stats['interaction_pattern']}")
    
    print(f"\n  Engagement Statistics: {detailed_stats['engagement_stats']}")
    
    print(f"\n  Generated Insights:")
    recommendation = detailed_stats['recommendation']
    for insight in recommendation['insights']:
        print(f"    - {insight}")
    
    print(f"\n  Suggestions:")
    for suggestion in recommendation['suggestions']:
        print(f"    - {suggestion}")
    
    print(f"\n  Recommended Strategy:")
    strategy = recommendation['recommended_strategy']
    print(f"    - Strategy: {strategy['strategy']}")
    print(f"    - Exploration rate: {strategy['exploration_rate']}")
    print(f"    - Description: {strategy['description']}")
    
    print("\nGetting dynamic weights based on user profile...")
    dynamic_weights = rec_engine.get_dynamic_weights(user_id=user_id)
    print(f"  Dynamic weights:")
    for key, value in dynamic_weights.items():
        print(f"    - {key}: {value:.4f}")
    
    print("\n✓ Enhanced user history demo completed!")
    
    return rec_engine, content_provider


def demo_edge_inference_and_encryption():
    print("\n" + "=" * 60)
    print("Demo 4: Edge Inference & Feature Encryption")
    print("=" * 60)
    
    device = "cpu"
    
    print("\nCreating sample model for edge optimization...")
    
    sample_model = nn.Sequential(
        nn.Linear(128, 256),
        nn.LayerNorm(256),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(256, 128),
        nn.LayerNorm(128),
        nn.ReLU(),
        nn.Linear(128, 64)
    ).to(device)
    
    print("\nCreating EdgeInferenceEngine...")
    
    encryption_config = FeatureEncryptionConfig(
        encryption_type="secure_hash",
        hash_algorithm="sha256",
        salt_length=16,
        privacy_noise_scale=0.01
    )
    
    edge_engine = EdgeInferenceEngine(
        device=device,
        use_quantization=True,
        use_pruning=True,
        use_caching=True,
        use_feature_encryption=True,
        encryption_config=encryption_config
    )
    
    print("\nGenerating calibration data...")
    calibration_data = torch.randn(100, 128, device=device)
    
    print("\nRegistering and optimizing model...")
    start_time = time.time()
    optimized_model = edge_engine.register_model(
        name="preference_model",
        model=sample_model,
        quantization_type="dynamic",
        pruning_amount=0.3,
        optimize_now=True,
        calibration_data=calibration_data
    )
    opt_time = time.time() - start_time
    
    print(f"  - Optimization time: {opt_time:.4f}s")
    
    print("\nTesting inference...")
    test_input = torch.randn(32, 128, device=device)
    
    start_time = time.time()
    with torch.no_grad():
        original_output = sample_model(test_input)
    original_time = time.time() - start_time
    
    start_time = time.time()
    optimized_output = edge_engine.infer("preference_model", test_input)
    optimized_time = time.time() - start_time
    
    print(f"  - Original model inference: {original_time:.4f}s")
    print(f"  - Optimized model inference: {optimized_time:.4f}s")
    print(f"  - Speedup: {original_time / optimized_time:.2f}x")
    
    output_diff = F.mse_loss(original_output, optimized_output).item()
    print(f"  - Output difference (MSE): {output_diff:.6f}")
    
    print("\nTesting feature encryption...")
    features = torch.randn(10, 128, device=device)
    
    print("\n  Encryption methods:")
    
    start_time = time.time()
    encrypted_noise = edge_engine.encrypt_features(features, encryption_type="noise")
    noise_time = time.time() - start_time
    print(f"    - Noise encryption: {noise_time:.4f}s")
    
    start_time = time.time()
    encrypted_hash = edge_engine.encrypt_features(features, encryption_type="hash")
    hash_time = time.time() - start_time
    print(f"    - Hash encryption: {hash_time:.4f}s")
    
    start_time = time.time()
    encrypted_dp = edge_engine.encrypt_features(features, encryption_type="dp")
    dp_time = time.time() - start_time
    print(f"    - DP encryption: {dp_time:.4f}s")
    
    print("\n  Comparing original vs encrypted:")
    original_norm = torch.norm(features[0]).item()
    noise_norm = torch.norm(encrypted_noise[0]).item()
    print(f"    - Original norm: {original_norm:.4f}")
    print(f"    - Noise encrypted norm: {noise_norm:.4f}")
    
    print("\nTesting secure aggregation...")
    feature_list = [torch.randn(128, device=device) for _ in range(5)]
    
    start_time = time.time()
    secure_agg = edge_engine.secure_aggregate_features(feature_list)
    secure_time = time.time() - start_time
    
    start_time = time.time()
    simple_agg = torch.stack(feature_list).mean(dim=0)
    simple_time = time.time() - start_time
    
    print(f"  - Secure aggregation: {secure_time:.4f}s")
    print(f"  - Simple aggregation: {simple_time:.4f}s")
    
    print("\nGetting inference statistics...")
    stats = edge_engine.get_inference_stats()
    print(f"  - Total inferences: {stats['total_inferences']}")
    print(f"  - Cache hits: {stats['cache_hits']}")
    print(f"  - Average latency: {stats['avg_latency_ms']:.4f}ms")
    print(f"  - Cache hit rate: {stats['cache_hit_rate']:.2%}")
    
    print("\nTesting inference caching...")
    cached_input = test_input[:1]
    
    start_time = time.time()
    _ = edge_engine.infer("preference_model", cached_input)
    first_time = time.time() - start_time
    
    start_time = time.time()
    _ = edge_engine.infer("preference_model", cached_input)
    cached_time = time.time() - start_time
    
    print(f"  - First inference: {first_time:.6f}s")
    print(f"  - Cached inference: {cached_time:.6f}s")
    print(f"  - Cache speedup: {first_time / cached_time:.2f}x")
    
    stats = edge_engine.get_inference_stats()
    print(f"\n  Updated cache hit rate: {stats['cache_hit_rate']:.2%}")
    
    print("\nTesting ModelCompressor...")
    compressor = ModelCompressor(device=device)
    
    model_to_compress = nn.Sequential(
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 128)
    ).to(device)
    
    compressed_model = compressor.compress(
        model_to_compress,
        compression_type="pruning",
        pruning_amount=0.5
    )
    
    compression_stats = compressor.get_compression_stats(model_to_compress, compressed_model)
    print(f"  - Original size: {compression_stats['original_size_bytes'] / 1024:.2f} KB")
    print(f"  - Compressed size: {compression_stats['compressed_size_bytes'] / 1024:.2f} KB")
    print(f"  - Size reduction: {compression_stats['size_reduction_ratio']:.2%}")
    print(f"  - Compression ratio: {compression_stats['compression_ratio']:.2f}x")
    
    print("\n✓ Edge inference and feature encryption demo completed!")
    
    return edge_engine


def demo_dynamic_adaptive_recommendation():
    print("\n" + "=" * 60)
    print("Demo 5: Dynamic Adaptive Recommendation with RL")
    print("=" * 60)
    
    device = settings.base_device
    
    print("\nCreating RecommendationEngine with RL adaptive weights...")
    rec_engine = RecommendationEngine(
        user_dim=128,
        item_dim=128,
        context_dim=128,
        hidden_dim=256,
        exploration_weight=0.1,
        diversity_weight=0.15,
        novelty_weight=0.1,
        relevance_weight=0.65,
        device=device,
        use_rl_adaptive_weights=True
    )
    
    content_provider = ContentProvider(
        num_items=1000,
        feature_dim=128,
        device=device
    )
    
    print("\nSimulating different user scenarios...")
    
    user_scenarios = [
        {
            'name': 'Cold Start User',
            'user_id': 1,
            'interactions': 0,
            'description': 'No interaction history'
        },
        {
            'name': 'Narrow Preference User',
            'user_id': 2,
            'interactions': 50,
            'dominant_type': 'travel',
            'description': 'Strong preference for travel'
        },
        {
            'name': 'Disengaged User',
            'user_id': 3,
            'interactions': 30,
            'low_engagement': True,
            'description': 'Declining engagement trend'
        },
        {
            'name': 'Balanced User',
            'user_id': 4,
            'interactions': 100,
            'description': 'Normal user with balanced history'
        }
    ]
    
    for scenario in user_scenarios:
        print(f"\n  {scenario['name']}:")
        print(f"    - {scenario['description']}")
        
        user_id = scenario['user_id']
        
        if scenario['interactions'] > 0:
            for i in range(scenario['interactions']):
                if scenario.get('dominant_type'):
                    type_samples = content_provider.sample_items(
                        1, item_type=scenario['dominant_type']
                    )
                    if type_samples:
                        item_id = type_samples[0]
                    else:
                        item_id = np.random.randint(0, 1000)
                else:
                    item_id = np.random.randint(0, 1000)
                
                if scenario.get('low_engagement'):
                    reward = 0.1 + np.random.uniform(0.0, 0.3)
                else:
                    reward = np.random.uniform(0.5, 1.0)
                
                rec_engine.update_history(
                    user_id=user_id,
                    item_id=item_id,
                    reward=reward,
                    content_provider=content_provider
                )
        
        user_profile = rec_engine.get_user_profile(user_id)
        
        dynamic_weights = rec_engine.get_dynamic_weights(user_id=user_id)
        
        exploration_rate = rec_engine.get_exploration_rate(user_profile)
        
        detailed_stats = rec_engine.get_detailed_user_stats(user_id)
        recommended_strategy = detailed_stats.get('recommendation', {}).get('recommended_strategy', {})
        
        print(f"    - History length: {user_profile.history_length}")
        print(f"    - Cold start: {user_profile.cold_start}")
        print(f"    - Preference diversity: {user_profile.preference_diversity:.4f}")
        print(f"    - Engagement score: {user_profile.engagement_score:.4f}")
        print(f"    - Exploration rate: {exploration_rate:.4f}")
        
        print(f"    - Dynamic weights:")
        for key, value in dynamic_weights.items():
            print(f"      - {key}: {value:.4f}")
        
        if recommended_strategy:
            print(f"    - Recommended strategy: {recommended_strategy.get('strategy', 'N/A')}")
            print(f"    - Strategy description: {recommended_strategy.get('description', 'N/A')}")
    
    print("\nGenerating recommendations for balanced user...")
    user_id = 4
    
    user_preference = torch.randn(128, device=device)
    user_state = torch.randn(128, device=device)
    
    recommendations = rec_engine.recommend(
        user_preference=user_preference,
        user_state=user_state,
        content_provider=content_provider,
        num_recommendations=5,
        user_id=user_id
    )
    
    print(f"\n  Generated {len(recommendations)} recommendations:")
    for i, rec in enumerate(recommendations):
        print(f"    Recommendation {i + 1}:")
        print(f"      - ID: {rec.id}")
        print(f"      - Type: {rec.type}")
        print(f"      - Score: {rec.score:.4f}")
        print(f"      - Relevance: {rec.relevance:.4f}")
        print(f"      - Novelty: {rec.novelty:.4f}")
        print(f"      - Diversity: {rec.diversity:.4f}")
    
    print("\nGetting recommendation metrics...")
    metrics = rec_engine.get_recommendation_metrics(
        recommendations,
        user_id=user_id,
        content_provider=content_provider
    )
    
    print(f"  - Average score: {metrics['avg_score']:.4f}")
    print(f"  - Average relevance: {metrics['avg_relevance']:.4f}")
    print(f"  - Average novelty: {metrics['avg_novelty']:.4f}")
    print(f"  - Intra-list diversity: {metrics['intra_list_diversity']:.4f}")
    print(f"  - Type diversity: {metrics['type_diversity']:.4f}")
    
    print("\nTesting RL weight update...")
    state = torch.cat([user_preference, user_state])
    reward = 0.8
    
    print(f"  - Updating weights with reward: {reward}")
    rec_engine.update_rl_weights(
        state=state,
        reward=reward,
        learning_rate=1e-4
    )
    print(f"  - RL weights updated successfully!")
    
    print("\nTesting DiversifiedReranker...")
    reranker = DiversifiedReranker(lambda_coef=0.5, device=device)
    
    num_items = 50
    item_features = torch.randn(num_items, 128, device=device)
    initial_scores = torch.rand(num_items, device=device)
    
    start_time = time.time()
    reranked_indices = reranker.rerank_fast(
        item_features=item_features,
        initial_scores=initial_scores,
        num_select=5
    )
    rerank_time = time.time() - start_time
    
    print(f"  - Reranked {num_items} items to 5 in {rerank_time:.4f}s")
    print(f"  - Selected indices: {reranked_indices}")
    
    print("\n✓ Dynamic adaptive recommendation demo completed!")
    
    return rec_engine


def run_all_optimized_demos():
    print("\n" + "=" * 60)
    print("Behavior Intelligence System - Optimized Demo")
    print("=" * 60)
    print(f"\nProject Version: 1.0.0 (Optimized)")
    print(f"Using Device: {settings.base_device}")
    print(f"PyTorch Version: {torch.__version__}")
    
    print("\n" + "=" * 60)
    print("Optimizations Summary:")
    print("=" * 60)
    print("""
    1. ✅ Sampling Optimization
       - Added exclude_item_ids parameter
       - Fixed edge cases for item type sampling
       - Improved replacement handling
    
    2. ✅ Diversity Calculation Optimization
       - Added memory-efficient chunked computation
       - Added approximate diversity calculation for large datasets
       - Added intra-list diversity metric
    
    3. ✅ Enhanced User History Statistics
       - Detailed reward statistics (mean, std, median, trends)
       - Session pattern analysis
       - Activity level computation
       - User insights generation
       - Recommended strategies based on behavior
    
    4. ✅ Dynamic Adaptive Recommendation
       - Context-aware weight adjustment
       - RL-based weight learning
       - Multi-scenario strategy selection
       - Diversified reranking
    
    5. ✅ Edge Inference Optimization
       - Dynamic/Static quantization
       - Model pruning
       - Inference caching
       - Feature encryption (noise, hash, DP)
       - Secure aggregation
    """)
    
    try:
        print("\n" + "=" * 60)
        print("Running Demos...")
        print("=" * 60)
        
        content_provider = demo_optimized_sampling()
        
        demo_optimized_diversity_calculation()
        
        rec_engine, _ = demo_enhanced_user_history()
        
        edge_engine = demo_edge_inference_and_encryption()
        
        _ = demo_dynamic_adaptive_recommendation()
        
        print("\n" + "=" * 60)
        print("All Optimized Demos Completed Successfully!")
        print("=" * 60)
        
        print("\nKey Features Demonstrated:")
        print("  ✓ Fixed sampling errors with exclusion support")
        print("  ✓ Optimized diversity calculation (memory-efficient & approximate)")
        print("  ✓ Detailed user profiling with insights generation")
        print("  ✓ Dynamic adaptive weights based on user state")
        print("  ✓ Edge optimization (quantization, pruning, caching)")
        print("  ✓ Feature encryption for privacy protection")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error during demo: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_optimized_demos()
    
    if success:
        print("\n" + "=" * 60)
        print("System Ready for Production!")
        print("=" * 60)
        print("""
        The behavior intelligence system is now optimized with:
        
        1. Data Layer
           - Robust sampling with exclusion
           - Memory-efficient diversity calculation
        
        2. Modeling Layer
           - Spatio-temporal GCN
           - VAE + Contrastive learning
           - RL-based dynamic adaptation
        
        3. Recommendation Layer
           - Context-aware ranking
           - Multi-objective optimization
           - Diversified reranking
        
        4. Edge Layer
           - Model quantization & pruning
           - Inference caching
           - Feature encryption
        
        5. Privacy Layer
           - Differential privacy
           - Secure aggregation
        
        Next steps:
        1. Collect real trajectory data
        2. Train models with actual user behavior
        3. Fine-tune hyperparameters
        4. Deploy edge optimization pipeline
        """)
    else:
        print("\nPlease check the errors above and try again.")
