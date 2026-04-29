import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass
import numpy as np
from collections import defaultdict
import math


@dataclass
class RecommendationItem:
    id: int
    type: str
    title: str
    description: str
    features: torch.Tensor
    score: float = 0.0
    relevance: float = 0.0
    novelty: float = 0.0
    diversity: float = 0.0
    expected_reward: float = 0.0


@dataclass
class UserProfile:
    user_id: int
    history_length: int
    preferred_types: Dict[str, int]
    preferred_categories: Dict[int, int]
    average_reward: float
    total_reward: float
    recent_rewards: List[float]
    activity_level: float
    last_active_time: float
    preference_diversity: float
    engagement_score: float
    cold_start: bool


class ContentProvider:
    def __init__(
        self,
        num_items: int = 1000,
        feature_dim: int = 128,
        num_categories: int = 10,
        device: str = "cpu"
    ):
        self.num_items = num_items
        self.feature_dim = feature_dim
        self.num_categories = num_categories
        self.device = device
        
        self.item_features = nn.Parameter(
            torch.randn(num_items, feature_dim),
            requires_grad=False
        ).to(device)
        
        self.item_categories = torch.randint(0, num_categories, (num_items,), device=device)
        
        self.item_types = torch.tensor(
            [i % 4 for i in range(num_items)],
            device=device
        )
        
        self.type_names = [
            "travel", "local_service", "entertainment", "habit_formation"
        ]
        
        self.type_indices = {name: idx for idx, name in enumerate(self.type_names)}
        
        self.popularity_scores = torch.rand(num_items, device=device)
        
        self.item_titles = [f"Item_{i:04d}" for i in range(num_items)]
        self.item_descriptions = [
            f"Description for item {i} in category {self.item_categories[i].item()}" 
            for i in range(num_items)
        ]
        
        self._item_features_norm = None
        self._cached_similarity_matrix = None
    
    def _normalize_features(self):
        if self._item_features_norm is None:
            self._item_features_norm = F.normalize(self.item_features, dim=-1)
        return self._item_features_norm
    
    def get_item_features(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_features[item_ids]
    
    def get_item_category(self, item_id: int) -> int:
        return self.item_categories[item_id].item()
    
    def get_item_type(self, item_id: int) -> str:
        type_idx = self.item_types[item_id].item()
        return self.type_names[type_idx]
    
    def get_item_type_idx(self, item_id: int) -> int:
        return self.item_types[item_id].item()
    
    def sample_items(
        self,
        num_samples: int,
        item_type: Optional[str] = None,
        allow_replacement: bool = False,
        exclude_item_ids: Optional[List[int]] = None
    ) -> List[int]:
        if item_type is not None and item_type in self.type_names:
            type_idx = self.type_indices[item_type]
            type_mask = self.item_types == type_idx
            type_item_ids = torch.where(type_mask)[0]
            
            if exclude_item_ids is not None and len(exclude_item_ids) > 0:
                exclude_set = set(exclude_item_ids)
                type_item_ids = torch.tensor(
                    [idx for idx in type_item_ids.tolist() if idx.item() not in exclude_set],
                    device=self.device
                )
            
            num_available = len(type_item_ids)
            
            if num_available == 0:
                return []
            
            if num_available < num_samples:
                if allow_replacement:
                    indices = torch.randint(0, num_available, (num_samples,), device=self.device)
                else:
                    indices = torch.randperm(num_available, device=self.device)
                return type_item_ids[indices].tolist()
            
            indices = torch.randperm(num_available, device=self.device)[:num_samples]
            return type_item_ids[indices].tolist()
        
        valid_item_ids = torch.arange(self.num_items, device=self.device)
        
        if exclude_item_ids is not None and len(exclude_item_ids) > 0:
            exclude_mask = torch.ones(self.num_items, dtype=torch.bool, device=self.device)
            exclude_mask[exclude_item_ids] = False
            valid_item_ids = torch.where(exclude_mask)[0]
        
        num_available = len(valid_item_ids)
        
        if num_available == 0:
            return []
        
        if num_samples > num_available:
            if allow_replacement:
                indices = torch.randint(0, num_available, (num_samples,), device=self.device)
            else:
                indices = torch.randperm(num_available, device=self.device)
            return valid_item_ids[indices].tolist()
        
        indices = torch.randperm(num_available, device=self.device)[:num_samples]
        return valid_item_ids[indices].tolist()
    
    def get_candidates(
        self,
        user_preference: torch.Tensor,
        num_candidates: int = 100,
        exploration_weight: float = 0.1,
        temperature: float = 1.0
    ) -> torch.Tensor:
        features_norm = self._normalize_features()
        
        if user_preference.dim() == 1:
            user_preference = user_preference.unsqueeze(0)
        
        user_norm = F.normalize(user_preference, dim=-1)
        
        similarity = torch.matmul(user_norm, features_norm.T).squeeze(0)
        
        if exploration_weight > 0:
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(similarity) + 1e-10) + 1e-10)
            scores = similarity + exploration_weight * gumbel_noise
        else:
            scores = similarity
        
        scores = scores / temperature
        
        num_candidates = min(num_candidates, self.num_items)
        _, top_indices = torch.topk(scores, num_candidates)
        
        return top_indices
    
    def batch_similarity(
        self,
        query_features: torch.Tensor,
        item_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        features_norm = self._normalize_features()
        
        if query_features.dim() == 1:
            query_features = query_features.unsqueeze(0)
        
        query_norm = F.normalize(query_features, dim=-1)
        
        if item_ids is not None:
            item_features = features_norm[item_ids]
            return torch.matmul(query_norm, item_features.T)
        
        return torch.matmul(query_norm, features_norm.T)


class ContextAwareRecommender(nn.Module):
    def __init__(
        self,
        user_dim: int = 128,
        item_dim: int = 128,
        context_dim: int = 128,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.user_dim = user_dim
        self.item_dim = item_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        
        self.user_encoder = nn.Sequential(
            nn.Linear(user_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.item_encoder = nn.Sequential(
            nn.Linear(item_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.feature_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 3),
            nn.Sigmoid()
        )
        
        self.interaction_layer = nn.Bilinear(hidden_dim, hidden_dim, hidden_dim)
    
    def forward(
        self,
        user_embedding: torch.Tensor,
        item_embedding: torch.Tensor,
        context_embedding: torch.Tensor
    ) -> torch.Tensor:
        user_encoded = self.user_encoder(user_embedding)
        item_encoded = self.item_encoder(item_embedding)
        context_encoded = self.context_encoder(context_embedding)
        
        if user_encoded.dim() == 2:
            user_encoded = user_encoded.unsqueeze(1)
            item_encoded = item_encoded.unsqueeze(1)
            context_encoded = context_encoded.unsqueeze(1)
        
        interaction = self.interaction_layer(user_encoded, item_encoded)
        
        cross_attn_output, _ = self.cross_attention(
            item_encoded,
            torch.cat([user_encoded, context_encoded], dim=1),
            torch.cat([user_encoded, context_encoded], dim=1)
        )
        
        combined_features = torch.cat(
            [user_encoded.squeeze(1), 
             item_encoded.squeeze(1), 
             context_encoded.squeeze(1),
             interaction.squeeze(1)],
            dim=-1
        )
        
        gate_input = torch.cat(
            [user_encoded.squeeze(1), item_encoded.squeeze(1), context_encoded.squeeze(1)],
            dim=-1
        )
        gate_weights = self.feature_gate(gate_input)
        
        gated_user = user_encoded.squeeze(1) * gate_weights[:, :self.hidden_dim]
        gated_item = item_encoded.squeeze(1) * gate_weights[:, self.hidden_dim:2*self.hidden_dim]
        gated_context = context_encoded.squeeze(1) * gate_weights[:, 2*self.hidden_dim:]
        
        final_combined = torch.cat(
            [gated_user, gated_item, gated_context, interaction.squeeze(1)],
            dim=-1
        )
        
        score = self.scorer(final_combined)
        
        return score
    
    def score_items(
        self,
        user_embedding: torch.Tensor,
        item_embeddings: torch.Tensor,
        context_embedding: torch.Tensor
    ) -> torch.Tensor:
        batch_size = user_embedding.shape[0]
        num_items = item_embeddings.shape[0]
        
        user_expanded = user_embedding.unsqueeze(1).expand(-1, num_items, -1)
        user_flat = user_expanded.reshape(batch_size * num_items, -1)
        
        item_flat = item_embeddings.expand(batch_size, num_items, -1).reshape(batch_size * num_items, -1)
        
        context_expanded = context_embedding.unsqueeze(1).expand(-1, num_items, -1)
        context_flat = context_expanded.reshape(batch_size * num_items, -1)
        
        scores = self.forward(user_flat, item_flat, context_flat)
        scores = scores.reshape(batch_size, num_items)
        
        return scores


class MultiObjectiveRecommender(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_objectives: int = 4,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_objectives = num_objectives
        self.dropout_rate = dropout_rate
        
        self.objective_names = [
            "relevance", "diversity", "novelty", "engagement"
        ]
        
        self.shared_encoder = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.objective_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            for _ in range(num_objectives)
        ])
        
        self.pareto_weights = nn.Parameter(
            torch.ones(num_objectives) / num_objectives,
            requires_grad=True
        )
        
        self.weight_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_objectives),
            nn.Softmax(dim=-1)
        )
    
    def forward(
        self,
        user_embedding: torch.Tensor,
        item_embedding: torch.Tensor,
        context_embedding: torch.Tensor,
        objective_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([user_embedding, item_embedding, context_embedding], dim=-1)
        
        shared_features = self.shared_encoder(combined)
        
        objective_scores = []
        for head in self.objective_heads:
            score = head(shared_features)
            objective_scores.append(score)
        
        objective_scores = torch.cat(objective_scores, dim=-1)
        
        if objective_weights is None:
            context_input = torch.cat([user_embedding, context_embedding], dim=-1)
            objective_weights = self.weight_predictor(context_input)
        
        weighted_score = torch.sum(objective_scores * objective_weights, dim=-1, keepdim=True)
        
        return weighted_score, objective_scores
    
    def get_objective_scores(
        self,
        user_embedding: torch.Tensor,
        item_embedding: torch.Tensor,
        context_embedding: torch.Tensor
    ) -> Dict[str, float]:
        with torch.no_grad():
            _, objective_scores = self.forward(
                user_embedding.unsqueeze(0),
                item_embedding.unsqueeze(0),
                context_embedding.unsqueeze(0)
            )
            
            scores = {
                name: objective_scores[0, i].item()
                for i, name in enumerate(self.objective_names)
            }
        
        return scores


class AdaptiveWeightLearner(nn.Module):
    def __init__(
        self,
        state_dim: int = 128,
        num_objectives: int = 4,
        hidden_dim: int = 64
    ):
        super().__init__()
        self.state_dim = state_dim
        self.num_objectives = num_objectives
        self.hidden_dim = hidden_dim
        
        self.weight_predictor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_objectives),
            nn.Softmax(dim=-1)
        )
        
        self.rl_value_head = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = self.weight_predictor(state)
        value = self.rl_value_head(state)
        return weights, value


class RecommendationEngine:
    def __init__(
        self,
        user_dim: int = 128,
        item_dim: int = 128,
        context_dim: int = 128,
        hidden_dim: int = 256,
        num_recommendations: int = 5,
        exploration_weight: float = 0.1,
        diversity_weight: float = 0.15,
        novelty_weight: float = 0.1,
        relevance_weight: float = 0.75,
        device: str = "cpu",
        use_rl_adaptive_weights: bool = True
    ):
        self.user_dim = user_dim
        self.item_dim = item_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.num_recommendations = num_recommendations
        self.exploration_weight = exploration_weight
        self.diversity_weight = diversity_weight
        self.novelty_weight = novelty_weight
        self.relevance_weight = relevance_weight
        self.device = device
        self.use_rl_adaptive_weights = use_rl_adaptive_weights
        
        self.context_aware_recommender = ContextAwareRecommender(
            user_dim, item_dim, context_dim, hidden_dim
        ).to(device)
        
        self.multi_objective_recommender = MultiObjectiveRecommender(
            max(user_dim, item_dim, context_dim),
            hidden_dim
        ).to(device)
        
        if use_rl_adaptive_weights:
            self.adaptive_weight_learner = AdaptiveWeightLearner(
                state_dim=user_dim + context_dim,
                num_objectives=4,
                hidden_dim=hidden_dim // 2
            ).to(device)
        
        self.user_history = defaultdict(list)
        self.item_popularity = defaultdict(int)
        self.user_total_rewards = defaultdict(float)
        self.user_last_interaction = defaultdict(float)
        self.user_category_counts = defaultdict(lambda: defaultdict(int))
        self.user_type_counts = defaultdict(lambda: defaultdict(int))
        self.user_engagement_scores = defaultdict(float)
        
        self.global_step = 0
        self.recommendation_types = [
            "travel", "local_service", "entertainment", "habit_formation"
        ]
        
        self._diversity_cache = {}
    
    def get_objective_weights(
        self,
        user_preference: torch.Tensor,
        user_state: torch.Tensor
    ) -> torch.Tensor:
        if self.use_rl_adaptive_weights and self.adaptive_weight_learner is not None:
            combined_state = torch.cat([user_preference, user_state], dim=-1)
            with torch.no_grad():
                weights, _ = self.adaptive_weight_learner(combined_state.unsqueeze(0))
                return weights.squeeze(0)
        
        weights = torch.tensor([
            self.relevance_weight,
            self.diversity_weight,
            self.novelty_weight,
            1.0 - (self.relevance_weight + self.diversity_weight + self.novelty_weight)
        ], device=self.device)
        
        return weights
    
    def recommend(
        self,
        user_preference: torch.Tensor,
        user_state: torch.Tensor,
        content_provider: ContentProvider,
        num_recommendations: Optional[int] = None,
        recommendation_type: Optional[str] = None,
        include_exploration: bool = True,
        user_id: Optional[int] = None
    ) -> List[RecommendationItem]:
        if num_recommendations is None:
            num_recommendations = self.num_recommendations
        
        context_embedding = user_state
        
        num_candidates = min(num_recommendations * 20, 200)
        exploration_w = self.exploration_weight if include_exploration else 0.0
        
        candidate_ids = content_provider.get_candidates(
            user_preference,
            num_candidates,
            exploration_w
        )
        
        if recommendation_type is not None:
            type_filtered_mask = torch.tensor([
                content_provider.get_item_type(idx.item()) == recommendation_type
                for idx in candidate_ids
            ], device=self.device)
            
            if type_filtered_mask.sum() > 0:
                candidate_ids = candidate_ids[type_filtered_mask]
            else:
                pass
        
        num_candidates_actual = len(candidate_ids)
        if num_candidates_actual == 0:
            return []
        
        num_recommendations = min(num_recommendations, num_candidates_actual)
        
        item_features = content_provider.get_item_features(candidate_ids)
        
        objective_weights = self.get_objective_weights(user_preference, user_state)
        
        with torch.no_grad():
            context_scores = self.context_aware_recommender.score_items(
                user_preference.unsqueeze(0),
                item_features,
                context_embedding.unsqueeze(0)
            ).squeeze(0)
            
            _, objective_scores = self.multi_objective_recommender(
                user_preference.unsqueeze(0).expand(num_candidates_actual, -1),
                item_features,
                context_embedding.unsqueeze(0).expand(num_candidates_actual, -1),
                objective_weights.unsqueeze(0)
            )
        
        relevance_scores = objective_scores[:, 0]
        diversity_scores = self._compute_diversity_scores_vectorized(item_features)
        novelty_scores = self._compute_novelty_scores_vectorized(candidate_ids, user_id)
        
        final_scores = (
            objective_weights[0] * context_scores +
            objective_weights[0] * relevance_scores +
            objective_weights[1] * diversity_scores +
            objective_weights[2] * novelty_scores
        )
        
        _, sorted_indices = torch.sort(final_scores, descending=True)
        
        selected_indices = []
        selected_features = []
        selected_item_ids = []
        
        for idx in sorted_indices:
            item_id = candidate_ids[idx].item()
            item_feat = item_features[idx]
            
            if len(selected_features) > 0:
                selected_stack = torch.stack(selected_features)
                similarities = F.cosine_similarity(
                    item_feat.unsqueeze(0),
                    selected_stack,
                    dim=-1
                )
                max_similarity = similarities.max().item()
                
                if max_similarity > 0.9 and len(selected_indices) >= num_recommendations // 2:
                    if torch.rand(1).item() > 0.3:
                        continue
            
            selected_indices.append(idx)
            selected_features.append(item_feat)
            selected_item_ids.append(item_id)
            
            if len(selected_indices) >= num_recommendations:
                break
        
        recommendations = []
        for idx in selected_indices:
            item_id = candidate_ids[idx].item()
            
            expected_reward = self._estimate_expected_reward(
                user_id, item_id, content_provider
            )
            
            recommendation = RecommendationItem(
                id=item_id,
                type=content_provider.get_item_type(item_id),
                title=content_provider.item_titles[item_id],
                description=content_provider.item_descriptions[item_id],
                features=item_features[idx],
                score=final_scores[idx].item(),
                relevance=relevance_scores[idx].item(),
                novelty=novelty_scores[idx].item(),
                diversity=diversity_scores[idx].item(),
                expected_reward=expected_reward
            )
            
            recommendations.append(recommendation)
        
        self.global_step += 1
        
        return recommendations
    
    def _compute_diversity_scores_vectorized(
        self,
        item_features: torch.Tensor,
        use_memory_efficient: bool = True,
        chunk_size: int = 100
    ) -> torch.Tensor:
        num_items = item_features.shape[0]
        
        if num_items <= 1:
            return torch.ones(num_items, device=self.device)
        
        features_norm = F.normalize(item_features, dim=-1)
        
        if use_memory_efficient and num_items > chunk_size:
            return self._compute_diversity_scores_chunked(
                features_norm, chunk_size
            )
        
        similarity_matrix = torch.matmul(features_norm, features_norm.T)
        
        torch.diagonal(similarity_matrix).fill_(-1.0)
        
        avg_similarities = (similarity_matrix.sum(dim=-1) + 1.0) / (num_items - 1)
        
        diversity_scores = 1.0 - avg_similarities
        
        return diversity_scores
    
    def _compute_diversity_scores_chunked(
        self,
        features_norm: torch.Tensor,
        chunk_size: int = 100
    ) -> torch.Tensor:
        num_items = features_norm.shape[0]
        diversity_scores = torch.zeros(num_items, device=self.device)
        
        for i in range(0, num_items, chunk_size):
            end_i = min(i + chunk_size, num_items)
            chunk_features = features_norm[i:end_i]
            
            chunk_similarities = torch.matmul(chunk_features, features_norm.T)
            
            for j in range(end_i - i):
                row_idx = i + j
                row = chunk_similarities[j]
                row[row_idx] = -1.0
                
                avg_sim = (row.sum() + 1.0) / (num_items - 1)
                diversity_scores[row_idx] = 1.0 - avg_sim
        
        return diversity_scores
    
    def _compute_diversity_scores_fast(
        self,
        item_features: torch.Tensor,
        top_k: int = 10,
        use_approximate: bool = True
    ) -> torch.Tensor:
        num_items = item_features.shape[0]
        
        if num_items <= 1:
            return torch.ones(num_items, device=self.device)
        
        features_norm = F.normalize(item_features, dim=-1)
        
        if use_approximate and num_items > 500:
            return self._compute_diversity_scores_approximate(
                features_norm, top_k
            )
        
        similarity_matrix = torch.matmul(features_norm, features_norm.T)
        
        torch.diagonal(similarity_matrix).fill_(float('-inf'))
        
        top_k = min(top_k, num_items - 1)
        top_similarities, _ = torch.topk(similarity_matrix, k=top_k, dim=-1)
        
        avg_top_similarity = top_similarities.mean(dim=-1)
        
        diversity_scores = 1.0 - avg_top_similarity
        
        return diversity_scores
    
    def _compute_diversity_scores_approximate(
        self,
        features_norm: torch.Tensor,
        num_samples: int = 50
    ) -> torch.Tensor:
        num_items = features_norm.shape[0]
        
        num_samples = min(num_samples, num_items - 1)
        
        sample_indices = torch.randperm(num_items, device=self.device)[:num_samples]
        sample_features = features_norm[sample_indices]
        
        similarity_to_samples = torch.matmul(features_norm, sample_features.T)
        
        avg_similarity = similarity_to_samples.mean(dim=-1)
        
        diversity_scores = 1.0 - avg_similarity
        
        return diversity_scores
    
    def _compute_intra_list_diversity(
        self,
        selected_features: torch.Tensor
    ) -> float:
        num_selected = selected_features.shape[0]
        
        if num_selected <= 1:
            return 1.0
        
        features_norm = F.normalize(selected_features, dim=-1)
        
        similarity_matrix = torch.matmul(features_norm, features_norm.T)
        
        upper_triangle = torch.triu(similarity_matrix, diagonal=1)
        
        num_pairs = num_selected * (num_selected - 1) / 2
        avg_similarity = upper_triangle.sum() / num_pairs
        
        intra_list_diversity = 1.0 - avg_similarity.item()
        
        return intra_list_diversity
    
    def _compute_novelty_scores_vectorized(
        self,
        item_ids: torch.Tensor,
        user_id: Optional[int] = None
    ) -> torch.Tensor:
        num_items = item_ids.shape[0]
        novelty_scores = torch.zeros(num_items, device=self.device)
        
        for i, item_id in enumerate(item_ids):
            global_pop = self.item_popularity.get(item_id.item(), 0)
            
            if user_id is not None:
                item_category = None
                item_type = None
                
                cat_count = 0
                type_count = 0
                
                if item_category is not None:
                    cat_count = self.user_category_counts[user_id].get(item_category, 0)
                if item_type is not None:
                    type_count = self.user_type_counts[user_id].get(item_type, 0)
                
                user_factor = 1.0 + cat_count + type_count
            else:
                user_factor = 1.0
            
            novelty_scores[i] = 1.0 / (1.0 + global_pop * user_factor)
        
        return novelty_scores
    
    def _estimate_expected_reward(
        self,
        user_id: Optional[int],
        item_id: int,
        content_provider: ContentProvider
    ) -> float:
        if user_id is None:
            return 0.5
        
        user_history = self.user_history.get(user_id, [])
        if len(user_history) == 0:
            return 0.5
        
        item_type = content_provider.get_item_type(item_id)
        type_count = self.user_type_counts[user_id].get(item_type, 0)
        
        total_history = len(user_history)
        if total_history == 0:
            return 0.5
        
        type_ratio = type_count / total_history
        
        avg_reward = self.user_total_rewards.get(user_id, 0.0) / total_history
        
        expected_reward = 0.5 * avg_reward + 0.3 * type_ratio + 0.2
        
        return min(max(expected_reward, 0.0), 1.0)
    
    def update_history(
        self,
        user_id: int,
        item_id: int,
        reward: float = 1.0,
        content_provider: Optional[ContentProvider] = None
    ):
        interaction = {
            'item_id': item_id,
            'reward': reward,
            'timestamp': self.global_step,
            'step': self.global_step
        }
        
        self.user_history[user_id].append(interaction)
        self.user_total_rewards[user_id] += reward
        self.user_last_interaction[user_id] = self.global_step
        self.item_popularity[item_id] += 1
        
        if content_provider is not None:
            item_type = content_provider.get_item_type(item_id)
            item_category = content_provider.get_item_category(item_id)
            
            self.user_type_counts[user_id][item_type] += 1
            self.user_category_counts[user_id][item_category] += 1
        
        if reward > 0.5:
            self.user_engagement_scores[user_id] = (
                0.9 * self.user_engagement_scores.get(user_id, 0.5) +
                0.1 * reward
            )
    
    def get_user_profile(self, user_id: int) -> UserProfile:
        history = self.user_history.get(user_id, [])
        history_length = len(history)
        
        cold_start = history_length < 10
        
        preferred_types = dict(self.user_type_counts.get(user_id, {}))
        preferred_categories = dict(self.user_category_counts.get(user_id, {}))
        
        total_reward = self.user_total_rewards.get(user_id, 0.0)
        average_reward = total_reward / history_length if history_length > 0 else 0.0
        
        recent_rewards = []
        for record in history[-min(10, history_length):]:
            recent_rewards.append(record.get('reward', 0.0))
        
        if history_length > 0:
            if len(preferred_types) > 0:
                total_type_count = sum(preferred_types.values())
                type_probs = [c / total_type_count for c in preferred_types.values()]
                preference_diversity = -sum(p * math.log(p + 1e-10) for p in type_probs)
                preference_diversity = preference_diversity / math.log(len(self.recommendation_types))
            else:
                preference_diversity = 1.0
        else:
            preference_diversity = 1.0
        
        engagement_score = self.user_engagement_scores.get(user_id, 0.5)
        
        if history_length > 0:
            last_active = self.user_last_interaction.get(user_id, 0)
            time_since_last = self.global_step - last_active
            activity_level = math.exp(-time_since_last / 100.0)
        else:
            activity_level = 0.0
        
        return UserProfile(
            user_id=user_id,
            history_length=history_length,
            preferred_types=preferred_types,
            preferred_categories=preferred_categories,
            average_reward=average_reward,
            total_reward=total_reward,
            recent_rewards=recent_rewards,
            activity_level=activity_level,
            last_active_time=self.user_last_interaction.get(user_id, 0),
            preference_diversity=preference_diversity,
            engagement_score=engagement_score,
            cold_start=cold_start
        )
    
    def update_rl_weights(
        self,
        state: torch.Tensor,
        reward: float,
        next_state: Optional[torch.Tensor] = None,
        done: bool = False,
        learning_rate: float = 1e-4
    ):
        if not self.use_rl_adaptive_weights or self.adaptive_weight_learner is None:
            return
        
        optimizer = torch.optim.Adam(self.adaptive_weight_learner.parameters(), lr=learning_rate)
        
        with torch.no_grad():
            weights, value = self.adaptive_weight_learner(state.unsqueeze(0))
        
        if next_state is not None:
            with torch.no_grad():
                _, next_value = self.adaptive_weight_learner(next_state.unsqueeze(0))
                target_value = reward + 0.99 * next_value * (1.0 - done)
        else:
            target_value = torch.tensor([[reward]], device=self.device)
        
        value_loss = F.mse_loss(value, target_value)
        
        weights = weights.squeeze(0)
        policy_loss = -torch.log(weights.sum()) * reward
        
        total_loss = value_loss + policy_loss
        
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.adaptive_weight_learner.parameters(), 1.0)
        optimizer.step()
    
    def get_exploration_rate(self, user_profile: UserProfile) -> float:
        if user_profile.cold_start:
            return 0.3
        elif user_profile.preference_diversity < 0.3:
            return 0.2
        elif user_profile.engagement_score < 0.3:
            return 0.15
        else:
            return self.exploration_weight
    
    def get_detailed_user_stats(self, user_id: int) -> Dict[str, Any]:
        history = self.user_history.get(user_id, [])
        history_length = len(history)
        
        if history_length == 0:
            return {
                'user_id': user_id,
                'history_length': 0,
                'cold_start': True,
                'message': 'No interaction history available'
            }
        
        rewards = [record.get('reward', 0.0) for record in history]
        timestamps = [record.get('timestamp', 0) for record in history]
        
        reward_stats = {
            'mean': np.mean(rewards),
            'std': np.std(rewards),
            'min': np.min(rewards),
            'max': np.max(rewards),
            'median': np.median(rewards),
            'recent_5_avg': np.mean(rewards[-5:]) if len(rewards) >= 5 else np.mean(rewards),
            'recent_10_avg': np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards),
            'trend': self._compute_reward_trend(rewards)
        }
        
        type_stats = dict(self.user_type_counts.get(user_id, {}))
        category_stats = dict(self.user_category_counts.get(user_id, {}))
        
        if type_stats:
            total_type = sum(type_stats.values())
            type_distribution = {k: v / total_type for k, v in type_stats.items()}
            dominant_type = max(type_distribution, key=type_distribution.get)
            dominant_type_ratio = type_distribution[dominant_type]
        else:
            type_distribution = {}
            dominant_type = None
            dominant_type_ratio = 0.0
        
        if category_stats:
            total_category = sum(category_stats.values())
            category_distribution = {k: v / total_category for k, v in category_stats.items()}
        else:
            category_distribution = {}
        
        session_stats = self._analyze_session_patterns(timestamps)
        
        engagement_stats = {
            'engagement_score': self.user_engagement_scores.get(user_id, 0.5),
            'total_reward': self.user_total_rewards.get(user_id, 0.0),
            'last_active_step': self.user_last_interaction.get(user_id, 0),
            'steps_since_last': self.global_step - self.user_last_interaction.get(user_id, 0),
            'activity_level': self._compute_activity_level(user_id)
        }
        
        cold_start = history_length < 10
        
        return {
            'user_id': user_id,
            'history_length': history_length,
            'cold_start': cold_start,
            'reward_stats': reward_stats,
            'type_stats': type_stats,
            'type_distribution': type_distribution,
            'dominant_type': dominant_type,
            'dominant_type_ratio': dominant_type_ratio,
            'category_stats': category_stats,
            'category_distribution': category_distribution,
            'session_stats': session_stats,
            'engagement_stats': engagement_stats,
            'recommendation': self._generate_user_insights(
                history_length, cold_start, reward_stats, dominant_type_ratio, engagement_stats
            )
        }
    
    def _compute_reward_trend(self, rewards: List[float]) -> str:
        if len(rewards) < 10:
            return 'insufficient_data'
        
        recent = rewards[-10:]
        earlier = rewards[-20:-10] if len(rewards) >= 20 else rewards[:10]
        
        recent_avg = np.mean(recent)
        earlier_avg = np.mean(earlier)
        
        if recent_avg > earlier_avg * 1.1:
            return 'improving'
        elif recent_avg < earlier_avg * 0.9:
            return 'declining'
        else:
            return 'stable'
    
    def _analyze_session_patterns(self, timestamps: List[int]) -> Dict[str, Any]:
        if len(timestamps) < 2:
            return {
                'num_sessions': 1,
                'avg_session_length': len(timestamps),
                'avg_interval_hours': 0,
                'pattern': 'new_user'
            }
        
        intervals = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
        
        avg_interval = np.mean(intervals) if intervals else 0
        
        session_threshold = 24
        
        sessions = []
        current_session = [timestamps[0]]
        
        for i in range(1, len(timestamps)):
            if timestamps[i] - timestamps[i-1] > session_threshold:
                sessions.append(current_session)
                current_session = [timestamps[i]]
            else:
                current_session.append(timestamps[i])
        
        if current_session:
            sessions.append(current_session)
        
        session_lengths = [len(s) for s in sessions]
        
        if avg_interval < 6:
            pattern = 'frequent'
        elif avg_interval < 24:
            pattern = 'daily'
        elif avg_interval < 72:
            pattern = 'weekly'
        else:
            pattern = 'occasional'
        
        return {
            'num_sessions': len(sessions),
            'avg_session_length': np.mean(session_lengths) if session_lengths else 1,
            'avg_interval_steps': avg_interval,
            'interaction_pattern': pattern,
            'session_lengths': session_lengths[:5] if len(session_lengths) > 5 else session_lengths
        }
    
    def _compute_activity_level(self, user_id: int) -> float:
        history = self.user_history.get(user_id, [])
        if len(history) == 0:
            return 0.0
        
        last_active = self.user_last_interaction.get(user_id, 0)
        time_since_last = self.global_step - last_active
        
        recency_factor = math.exp(-time_since_last / 100.0)
        
        frequency_factor = min(len(history) / 20.0, 1.0)
        
        engagement = self.user_engagement_scores.get(user_id, 0.5)
        
        activity_level = 0.4 * recency_factor + 0.3 * frequency_factor + 0.3 * engagement
        
        return activity_level
    
    def _generate_user_insights(
        self,
        history_length: int,
        cold_start: bool,
        reward_stats: Dict,
        dominant_type_ratio: float,
        engagement_stats: Dict
    ) -> Dict[str, Any]:
        insights = []
        suggestions = []
        
        if cold_start:
            insights.append("User is in cold start phase - limited history available")
            suggestions.append("Use exploration-focused strategy")
            suggestions.append("Leverage popularity-based recommendations")
        
        if dominant_type_ratio > 0.6:
            insights.append(f"User shows strong preference for specific content type ({dominant_type_ratio:.1%})")
            suggestions.append("Consider diversifying recommendations to increase discovery")
        
        if reward_stats.get('trend') == 'improving':
            insights.append("User engagement trend is positive - recent recommendations are performing better")
            suggestions.append("Continue current strategy, monitor for consistency")
        elif reward_stats.get('trend') == 'declining':
            insights.append("User engagement trend is declining - need strategy adjustment")
            suggestions.append("Increase exploration rate")
            suggestions.append("Try different recommendation types")
        
        if engagement_stats.get('steps_since_last', 0) > 50:
            insights.append("User has been inactive for an extended period")
            suggestions.append("Consider re-engagement campaigns")
            suggestions.append("Offer fresh, popular content")
        
        if reward_stats.get('recent_5_avg', 0) > reward_stats.get('mean', 0) * 1.2:
            insights.append("Recent recommendations are performing above average")
            suggestions.append("Analyze what's working and replicate successful patterns")
        
        return {
            'insights': insights,
            'suggestions': suggestions,
            'recommended_strategy': self._get_recommended_strategy(
                cold_start, dominant_type_ratio, reward_stats, engagement_stats
            )
        }
    
    def _get_recommended_strategy(
        self,
        cold_start: bool,
        dominant_type_ratio: float,
        reward_stats: Dict,
        engagement_stats: Dict
    ) -> Dict[str, Any]:
        if cold_start:
            return {
                'strategy': 'exploration_focused',
                'exploration_rate': 0.3,
                'diversity_weight': 0.25,
                'novelty_weight': 0.2,
                'use_popularity': True,
                'description': 'Focus on exploration to learn user preferences'
            }
        
        if dominant_type_ratio > 0.7:
            return {
                'strategy': 'balance_diversity',
                'exploration_rate': 0.2,
                'diversity_weight': 0.3,
                'novelty_weight': 0.15,
                'use_popularity': False,
                'description': 'User shows strong preference - increase diversity to prevent filter bubble'
            }
        
        if reward_stats.get('trend') == 'declining':
            return {
                'strategy': 'recovery',
                'exploration_rate': 0.25,
                'diversity_weight': 0.2,
                'novelty_weight': 0.2,
                'use_popularity': True,
                'description': 'Engagement declining - increase exploration and try new approaches'
            }
        
        return {
            'strategy': 'balanced',
            'exploration_rate': 0.1,
            'diversity_weight': 0.15,
            'novelty_weight': 0.1,
            'use_popularity': False,
            'description': 'Standard balanced strategy'
        }
    
    def get_dynamic_weights(
        self,
        user_id: Optional[int] = None,
        user_profile: Optional[UserProfile] = None
    ) -> Dict[str, float]:
        if user_profile is None and user_id is not None:
            user_profile = self.get_user_profile(user_id)
        
        if user_profile is None:
            return {
                'relevance': self.relevance_weight,
                'diversity': self.diversity_weight,
                'novelty': self.novelty_weight,
                'exploration': self.exploration_weight
            }
        
        if user_profile.cold_start:
            weights = {
                'relevance': 0.4,
                'diversity': 0.25,
                'novelty': 0.2,
                'exploration': 0.15
            }
        elif user_profile.preference_diversity < 0.3:
            weights = {
                'relevance': 0.5,
                'diversity': 0.3,
                'novelty': 0.1,
                'exploration': 0.1
            }
        elif user_profile.engagement_score < 0.4:
            weights = {
                'relevance': 0.45,
                'diversity': 0.2,
                'novelty': 0.25,
                'exploration': 0.1
            }
        else:
            weights = {
                'relevance': self.relevance_weight,
                'diversity': self.diversity_weight,
                'novelty': self.novelty_weight,
                'exploration': self.exploration_weight
            }
        
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}
        
        return weights
    
    def batch_recommend(
        self,
        user_ids: List[int],
        user_preferences: Dict[int, torch.Tensor],
        user_states: Dict[int, torch.Tensor],
        content_provider: ContentProvider,
        num_recommendations: int = 5
    ) -> Dict[int, List[RecommendationItem]]:
        results = {}
        
        for user_id in user_ids:
            user_preference = user_preferences.get(user_id)
            user_state = user_states.get(user_id)
            
            if user_preference is None or user_state is None:
                results[user_id] = []
                continue
            
            recommendations = self.recommend(
                user_preference=user_preference,
                user_state=user_state,
                content_provider=content_provider,
                num_recommendations=num_recommendations,
                user_id=user_id
            )
            
            results[user_id] = recommendations
        
        return results
    
    def get_recommendation_metrics(
        self,
        recommendations: List[RecommendationItem],
        user_id: Optional[int] = None,
        content_provider: Optional[ContentProvider] = None
    ) -> Dict[str, float]:
        if not recommendations:
            return {
                'avg_score': 0.0,
                'avg_relevance': 0.0,
                'avg_novelty': 0.0,
                'avg_diversity': 0.0,
                'intra_list_diversity': 0.0,
                'type_diversity': 0.0
            }
        
        scores = [r.score for r in recommendations]
        relevances = [r.relevance for r in recommendations]
        novelties = [r.novelty for r in recommendations]
        diversities = [r.diversity for r in recommendations]
        
        if content_provider is not None and len(recommendations) > 1:
            features = torch.stack([r.features for r in recommendations])
            intra_list_diversity = self._compute_intra_list_diversity(features)
        else:
            intra_list_diversity = 0.0
        
        types = [r.type for r in recommendations]
        if len(types) > 1:
            type_counts = defaultdict(int)
            for t in types:
                type_counts[t] += 1
            
            type_probs = [c / len(types) for c in type_counts.values()]
            type_diversity = -sum(p * math.log(p + 1e-10) for p in type_probs)
            type_diversity = type_diversity / math.log(len(self.recommendation_types))
        else:
            type_diversity = 0.0
        
        return {
            'avg_score': np.mean(scores),
            'avg_relevance': np.mean(relevances),
            'avg_novelty': np.mean(novelties),
            'avg_diversity': np.mean(diversities),
            'intra_list_diversity': intra_list_diversity,
            'type_diversity': type_diversity,
            'num_recommendations': len(recommendations)
        }


class DiversifiedReranker:
    def __init__(
        self,
        lambda_coef: float = 0.5,
        device: str = "cpu"
    ):
        self.lambda_coef = lambda_coef
        self.device = device
    
    def rerank(
        self,
        item_features: torch.Tensor,
        initial_scores: torch.Tensor,
        num_select: int
    ) -> List[int]:
        num_items = item_features.shape[0]
        
        if num_items <= num_select:
            return list(range(num_items))
        
        features_norm = F.normalize(item_features, dim=-1)
        
        selected_indices = []
        remaining_indices = set(range(num_items))
        
        _, best_initial = initial_scores.max(dim=0)
        first_idx = best_initial.item()
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        for _ in range(num_select - 1):
            best_score = float('-inf')
            best_idx = None
            
            selected_stack = item_features[selected_indices]
            selected_norm = F.normalize(selected_stack, dim=-1)
            
            for idx in remaining_indices:
                item_feat = item_features[idx]
                item_norm = F.normalize(item_feat, dim=-1)
                
                similarities = F.cosine_similarity(
                    item_norm.unsqueeze(0),
                    selected_norm,
                    dim=-1
                )
                max_similarity = similarities.max().item()
                
                diversity_penalty = max_similarity
                
                score = (1 - self.lambda_coef) * initial_scores[idx] - \
                        self.lambda_coef * diversity_penalty
                
                if score > best_score:
                    best_score = score
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)
        
        return selected_indices
    
    def rerank_fast(
        self,
        item_features: torch.Tensor,
        initial_scores: torch.Tensor,
        num_select: int
    ) -> List[int]:
        num_items = item_features.shape[0]
        
        if num_items <= num_select:
            return list(range(num_items))
        
        features_norm = F.normalize(item_features, dim=-1)
        
        _, sorted_indices = torch.sort(initial_scores, descending=True)
        top_candidates = sorted_indices[:num_select * 3].tolist()
        
        if len(top_candidates) <= num_select:
            return top_candidates
        
        candidate_features = features_norm[top_candidates]
        
        similarity_matrix = torch.matmul(candidate_features, candidate_features.T)
        
        selected = [0]
        available = set(range(1, len(top_candidates)))
        
        for _ in range(num_select - 1):
            best_score = float('-inf')
            best_idx = None
            
            for idx in available:
                max_sim = similarity_matrix[idx, selected].max().item()
                
                score = (1 - self.lambda_coef) * initial_scores[top_candidates[idx]] - \
                        self.lambda_coef * max_sim
                
                if score > best_score:
                    best_score = score
                    best_idx = idx
            
            if best_idx is not None:
                selected.append(best_idx)
                available.remove(best_idx)
        
        return [top_candidates[i] for i in selected]
