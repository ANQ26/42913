import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
import numpy as np


class BehaviorEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout_rate: float = 0.1,
        use_gru: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.use_gru = use_gru
        
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        if use_gru:
            self.temporal_encoder = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout_rate if num_layers > 1 else 0,
                bidirectional=True
            )
            
            self.output_projection = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            )
        else:
            self.temporal_encoder = nn.Sequential(*[
                nn.Sequential(
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dilation=2**i),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate)
                )
                for i in range(num_layers)
            ])
            
            self.output_projection = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=4,
            dropout=dropout_rate,
            batch_first=True
        )
    
    def forward(
        self,
        behavior_sequence: torch.Tensor,
        sequence_lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, feat_dim = behavior_sequence.shape
        
        x = self.input_projection(behavior_sequence)
        
        if self.use_gru:
            if sequence_lengths is not None:
                packed_input = nn.utils.rnn.pack_padded_sequence(
                    x, sequence_lengths.cpu(),
                    batch_first=True, enforce_sorted=False
                )
                packed_output, hidden = self.temporal_encoder(packed_input)
                temporal_output, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_output, batch_first=True
                )
            else:
                temporal_output, hidden = self.temporal_encoder(x)
            
            output = self.output_projection(temporal_output)
        else:
            x = x.transpose(1, 2)
            temporal_output = self.temporal_encoder(x)
            temporal_output = temporal_output.transpose(1, 2)
            output = self.output_projection(temporal_output)
        
        attn_output, attn_weights = self.attention(output, output, output)
        
        return attn_output, attn_weights


class FeatureExtractor(nn.Module):
    def __init__(
        self,
        spatial_input_dim: int,
        temporal_input_dim: int,
        behavior_input_dim: int,
        hidden_dim: int = 256,
        output_dim: int = 128,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.spatial_input_dim = spatial_input_dim
        self.temporal_input_dim = temporal_input_dim
        self.behavior_input_dim = behavior_input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.dropout_rate = dropout_rate
        
        self.spatial_encoder = nn.Sequential(
            nn.Linear(spatial_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        self.temporal_encoder = nn.Sequential(
            nn.Linear(temporal_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        self.behavior_encoder = nn.Sequential(
            nn.Linear(behavior_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        total_hidden = (hidden_dim // 2) * 3
        self.fusion_layer = nn.Sequential(
            nn.Linear(total_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.attention_gate = nn.Sequential(
            nn.Linear(total_hidden, total_hidden),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        spatial_features: torch.Tensor,
        temporal_features: torch.Tensor,
        behavior_features: torch.Tensor
    ) -> torch.Tensor:
        spatial_encoded = self.spatial_encoder(spatial_features)
        temporal_encoded = self.temporal_encoder(temporal_features)
        behavior_encoded = self.behavior_encoder(behavior_features)
        
        if spatial_encoded.dim() == 3 and temporal_encoded.dim() == 3:
            spatial_encoded = spatial_encoded.mean(dim=1)
            temporal_encoded = temporal_encoded.mean(dim=1)
            behavior_encoded = behavior_encoded.mean(dim=1) if behavior_encoded.dim() == 3 else behavior_encoded
        
        concatenated = torch.cat([spatial_encoded, temporal_encoded, behavior_encoded], dim=-1)
        
        attention_weights = self.attention_gate(concatenated)
        weighted_features = concatenated * attention_weights
        
        fused_features = self.fusion_layer(weighted_features)
        
        return fused_features


class PreferenceModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        preference_dim: int = 64,
        num_preference_factors: int = 8,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.preference_dim = preference_dim
        self.num_preference_factors = num_preference_factors
        self.dropout_rate = dropout_rate
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.preference_factors = nn.Parameter(
            torch.randn(num_preference_factors, preference_dim)
        )
        
        self.factor_attention = nn.Sequential(
            nn.Linear(hidden_dim, num_preference_factors),
            nn.Softmax(dim=-1)
        )
        
        self.preference_projection = nn.Sequential(
            nn.Linear(hidden_dim + preference_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, preference_dim)
        )
        
        self.preference_decay = nn.Sequential(
            nn.Linear(preference_dim, preference_dim),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        state_features: torch.Tensor,
        previous_preference: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = state_features.shape[0]
        
        encoded = self.encoder(state_features)
        
        factor_attention = self.factor_attention(encoded)
        
        weighted_factors = torch.matmul(factor_attention, self.preference_factors)
        
        combined = torch.cat([encoded, weighted_factors], dim=-1)
        
        current_preference = self.preference_projection(combined)
        
        if previous_preference is not None:
            decay_factor = self.preference_decay(current_preference)
            updated_preference = decay_factor * previous_preference + (1 - decay_factor) * current_preference
        else:
            updated_preference = current_preference
        
        return updated_preference, factor_attention
    
    def compute_preference_similarity(
        self,
        preference1: torch.Tensor,
        preference2: torch.Tensor
    ) -> torch.Tensor:
        preference1_norm = F.normalize(preference1, dim=-1)
        preference2_norm = F.normalize(preference2, dim=-1)
        
        similarity = torch.sum(preference1_norm * preference2_norm, dim=-1)
        
        return similarity


class StateModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        state_dim: int = 64,
        num_state_components: int = 5,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.num_state_components = num_state_components
        self.dropout_rate = dropout_rate
        
        self.context_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.component_embeddings = nn.Parameter(
            torch.randn(num_state_components, state_dim)
        )
        
        self.component_attention = nn.Sequential(
            nn.Linear(hidden_dim, num_state_components),
            nn.Softmax(dim=-1)
        )
        
        self.state_composition = nn.Sequential(
            nn.Linear(hidden_dim + state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim)
        )
        
        self.temporal_state_update = nn.GRUCell(state_dim, state_dim)
        
        self.state_predictor = nn.Sequential(
            nn.Linear(state_dim, state_dim),
            nn.LayerNorm(state_dim),
            nn.ReLU(),
            nn.Linear(state_dim, state_dim)
        )
    
    def forward(
        self,
        context_features: torch.Tensor,
        previous_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = context_features.shape[0]
        
        context_encoded = self.context_encoder(context_features)
        
        component_attention = self.component_attention(context_encoded)
        
        weighted_components = torch.matmul(component_attention, self.component_embeddings)
        
        combined = torch.cat([context_encoded, weighted_components], dim=-1)
        
        base_state = self.state_composition(combined)
        
        if previous_state is not None:
            updated_state = self.temporal_state_update(base_state, previous_state)
        else:
            updated_state = base_state
        
        predicted_next_state = self.state_predictor(updated_state)
        
        return updated_state, component_attention
    
    def get_state_entropy(self, state: torch.Tensor) -> torch.Tensor:
        state_normalized = F.softmax(state, dim=-1)
        entropy = -torch.sum(state_normalized * torch.log(state_normalized + 1e-10), dim=-1)
        return entropy
    
    def compute_state_distance(
        self,
        state1: torch.Tensor,
        state2: torch.Tensor
    ) -> torch.Tensor:
        return torch.norm(state1 - state2, dim=-1)
