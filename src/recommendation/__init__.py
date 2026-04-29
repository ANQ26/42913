import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass
import numpy as np
from collections import defaultdict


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


class ContentProvider:
    def __init__(
        self,
        num_items: int = 1000,
        feature_dim: int = 128,
        num_categories: int = 10
    ):
        self.num_items = num_items
        self.feature_dim = feature_dim
        self.num_categories = num_categories
        
        self.item_features = nn.Parameter(
            torch.randn(num_items, feature_dim),
            requires_grad=False
        )
        
        self.item_categories = torch.randint(0, num_categories, (num_items,))
        
        self.item_types = torch.tensor([
            i % 4 for i in range(num_items)
        ])
        
        self.type_names = [
            "travel", "local_service", "entertainment", "habit_formation"
        ]
        
        self.popularity_scores = torch.rand(num_items)
    
    def get_item_features(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_features[item_ids]
    
    def get_item_category(self, item_id: int) -> int:
        return self.item_categories[item_id].item()
    
    def get_item_type(self, item_id: int) -> str:
        type_idx = self.item_types[item_id].item()
        return self.type_names[type_idx]
    
    def sample_items(
        self,
        num_samples: int,
        item_type: Optional[str] = None
    ) -> List[int]:
        if item_type is not None and item_type in self.type_names:
            type_idx = self.type_names.index(item_type)
            type_mask = self.item_types == type_idx
            type_item_ids = torch.where(type_mask)[0].tolist()
            
            if len(type_item_ids) < num_samples:
                return type_item_ids
            
            return np.random.choice(type_item_ids, num_samples, replace=False).tolist()
        
        return np.random.choice(self.num_items, num_samples, replace=False).tolist()
    
    def get_candidates(
        self,
        user_preference: torch.Tensor,
        num_candidates: int = 100,
        exploration_weight: float = 0.1
    ) -> torch.Tensor:
        similarity = F.cosine_similarity(
            user_preference.unsqueeze(0),
            self.item_features,
            dim=-1
        )
        
        exploration_noise = torch.randn_like(similarity) * exploration_weight
        
        scores = similarity + exploration_noise
        
        _, top_indices = torch.topk(scores, num_candidates)
        
        return top_indices


class ContextAwareRecommender(nn.Module):
    def __init__(
        self,
        user_dim: int = 128,
        item_dim: int = 128,
        context_dim: int = 128,
        hidden_dim: int = 256,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.user_dim = user_dim
        self.item_dim = item_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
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
        
        self.context_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=dropout_rate,
            batch_first=True
        )
        
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 1)
        )
        
        self.feature_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 3),
            nn.Sigmoid()
        )
    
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
        if item_encoded.dim() == 2:
            item_encoded = item_encoded.unsqueeze(1)
        if context_encoded.dim() == 2:
            context_encoded = context_encoded.unsqueeze(1)
        
        context_enhanced, _ = self.context_attention(
            item_encoded,
            torch.cat([user_encoded, context_encoded], dim=1),
            torch.cat([user_encoded, context_encoded], dim=1)
        )
        
        user_encoded = user_encoded.squeeze(1) if user_encoded.shape[1] == 1 else user_encoded
        item_encoded = item_encoded.squeeze(1) if item_encoded.shape[1] == 1 else item_encoded
        context_encoded = context_encoded.squeeze(1) if context_encoded.shape[1] == 1 else context_encoded
        context_enhanced = context_enhanced.squeeze(1) if context_enhanced.shape[1] == 1 else context_enhanced
        
        combined = torch.cat([user_encoded, context_enhanced, context_encoded], dim=-1)
        
        gate_weights = self.feature_gate(combined)
        gated_combined = combined * gate_weights
        
        score = self.scorer(gated_combined)
        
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
            torch.ones(num_objectives) / num_objectives
        )
        
        self.weight_predictor = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_objectives),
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


class RecommendationEngine:
    def __init__(
        self,
        user_dim: int = 128,
        item_dim: int = 128,
        context_dim: int = 128,
        hidden_dim: int = 256,
        num_recommendations: int = 5,
        exploration_weight: float = 0.1,
        diversity_weight: float = 0.1,
        novelty_weight: float = 0.05,
        device: str = "cpu"
    ):
        self.user_dim = user_dim
        self.item_dim = item_dim
        self.context_dim = context_dim
        self.hidden_dim = hidden_dim
        self.num_recommendations = num_recommendations
        self.exploration_weight = exploration_weight
        self.diversity_weight = diversity_weight
        self.novelty_weight = novelty_weight
        self.device = device
        
        self.context_aware_recommender = ContextAwareRecommender(
            user_dim, item_dim, context_dim, hidden_dim
        ).to(device)
        
        self.multi_objective_recommender = MultiObjectiveRecommender(
            max(user_dim, item_dim, context_dim),
            hidden_dim
        ).to(device)
        
        self.user_history = defaultdict(list)
        self.item_popularity = defaultdict(int)
        
        self.recommendation_types = [
            "travel", "local_service", "entertainment", "habit_formation"
        ]
    
    def recommend(
        self,
        user_preference: torch.Tensor,
        user_state: torch.Tensor,
        content_provider: ContentProvider,
        num_recommendations: Optional[int] = None,
        recommendation_type: Optional[str] = None,
        include_exploration: bool = True
    ) -> List[RecommendationItem]:
        if num_recommendations is None:
            num_recommendations = self.num_recommendations
        
        context_embedding = user_state
        
        num_candidates = min(num_recommendations * 10, 100)
        candidate_ids = content_provider.get_candidates(
            user_preference,
            num_candidates,
            self.exploration_weight if include_exploration else 0.0
        )
        
        if recommendation_type is not None:
            type_filtered_ids = []
            for item_id in candidate_ids:
                if content_provider.get_item_type(item_id.item()) == recommendation_type:
                    type_filtered_ids.append(item_id)
            
            if len(type_filtered_ids) > 0:
                candidate_ids = torch.tensor(type_filtered_ids, device=self.device)
        
        item_features = content_provider.get_item_features(candidate_ids)
        
        with torch.no_grad():
            context_scores = self.context_aware_recommender.score_items(
                user_preference.unsqueeze(0),
                item_features,
                context_embedding.unsqueeze(0)
            ).squeeze(0)
            
            _, objective_scores = self.multi_objective_recommender(
                user_preference.unsqueeze(0).expand(num_candidates, -1),
                item_features,
                context_embedding.unsqueeze(0).expand(num_candidates, -1)
            )
        
        relevance_scores = objective_scores[:, 0]
        diversity_scores = self._compute_diversity_scores(item_features, user_preference)
        novelty_scores = self._compute_novelty_scores(candidate_ids)
        
        final_scores = (
            context_scores +
            relevance_scores +
            self.diversity_weight * diversity_scores +
            self.novelty_weight * novelty_scores
        )
        
        _, top_indices = torch.topk(final_scores, num_recommendations)
        
        recommendations = []
        for idx in top_indices:
            item_id = candidate_ids[idx].item()
            
            recommendation = RecommendationItem(
                id=item_id,
                type=content_provider.get_item_type(item_id),
                title=f"Recommendation {item_id}",
                description=f"A personalized recommendation based on your behavior",
                features=item_features[idx],
                score=final_scores[idx].item(),
                relevance=relevance_scores[idx].item(),
                novelty=novelty_scores[idx].item(),
                diversity=diversity_scores[idx].item()
            )
            
            recommendations.append(recommendation)
        
        return recommendations
    
    def _compute_diversity_scores(
        self,
        item_features: torch.Tensor,
        user_preference: torch.Tensor
    ) -> torch.Tensor:
        num_items = item_features.shape[0]
        diversity_scores = torch.zeros(num_items, device=self.device)
        
        for i in range(num_items):
            other_items = torch.cat([item_features[:i], item_features[i+1:]])
            if len(other_items) > 0:
                similarities = F.cosine_similarity(
                    item_features[i].unsqueeze(0),
                    other_items,
                    dim=-1
                )
                diversity_scores[i] = 1.0 - similarities.mean()
            else:
                diversity_scores[i] = 1.0
        
        return diversity_scores
    
    def _compute_novelty_scores(
        self,
        item_ids: torch.Tensor
    ) -> torch.Tensor:
        num_items = item_ids.shape[0]
        novelty_scores = torch.zeros(num_items, device=self.device)
        
        for i, item_id in enumerate(item_ids):
            pop_count = self.item_popularity.get(item_id.item(), 0)
            novelty_scores[i] = 1.0 / (1.0 + pop_count)
        
        return novelty_scores
    
    def update_history(self, user_id: int, item_id: int, reward: float = 1.0):
        self.user_history[user_id].append({
            'item_id': item_id,
            'reward': reward,
            'timestamp': torch.Tensor([len(self.user_history[user_id])])
        })
        
        self.item_popularity[item_id] = self.item_popularity.get(item_id, 0) + 1
    
    def get_user_profile(self, user_id: int) -> Dict[str, Any]:
        history = self.user_history.get(user_id, [])
        
        if len(history) == 0:
            return {
                'user_id': user_id,
                'history_length': 0,
                'preferred_types': {},
                'average_reward': 0.0
            }
        
        type_counts = defaultdict(int)
        total_reward = 0.0
        
        for record in history:
            type_counts['all'] += 1
            total_reward += record['reward']
        
        return {
            'user_id': user_id,
            'history_length': len(history),
            'preferred_types': dict(type_counts),
            'average_reward': total_reward / len(history)
        }
