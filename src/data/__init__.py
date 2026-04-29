import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple, List
import numpy as np


class SpatialGCN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout_rate: float = 0.1,
        use_attention: bool = True,
        gcn_type: str = "GCNConv"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.use_attention = use_attention
        
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        gcn_layer_class = self._get_gcn_layer_class(gcn_type)
        
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            
            if gcn_type == "GATConv":
                self.convs.append(gcn_layer_class(in_dim, out_dim // 8, heads=8, concat=True))
            else:
                self.convs.append(gcn_layer_class(in_dim, out_dim))
            
            self.norms.append(nn.LayerNorm(out_dim))
        
        self.dropout = nn.Dropout(dropout_rate)
        
        if use_attention:
            self.attention = nn.Sequential(
                nn.Linear(output_dim, output_dim // 2),
                nn.Tanh(),
                nn.Linear(output_dim // 2, 1)
            )
    
    def _get_gcn_layer_class(self, gcn_type: str):
        gcn_types = {
            "GCNConv": GCNConv,
            "GATConv": GATConv,
            "SAGEConv": SAGEConv
        }
        return gcn_types.get(gcn_type, GCNConv)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            if edge_attr is not None:
                x = conv(x, edge_index, edge_attr)
            else:
                x = conv(x, edge_index)
            
            x = self.norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        
        if self.use_attention:
            attn_weights = F.softmax(self.attention(x), dim=0)
            x = x * attn_weights
        
        return x


class TemporalGCN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout_rate: float = 0.1,
        use_attention: bool = True,
        gcn_type: str = "GCNConv"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.use_attention = use_attention
        
        self.spatial_gcn = SpatialGCN(
            input_dim, hidden_dim, hidden_dim,
            num_layers, dropout_rate, use_attention, gcn_type
        )
        
        self.temporal_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.output_projection = nn.Linear(hidden_dim * 2, output_dim)
        
        if use_attention:
            self.temporal_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim * 2,
                num_heads=4,
                dropout=dropout_rate
            )
    
    def forward(
        self,
        x: torch.Tensor,
        spatial_edge_index: torch.Tensor,
        temporal_sequence_lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, seq_len, num_nodes, feat_dim = x.shape
        
        x_reshaped = x.reshape(batch_size * seq_len, num_nodes, feat_dim)
        
        spatial_embeddings = []
        for i in range(batch_size * seq_len):
            node_emb = self.spatial_gcn(x_reshaped[i], spatial_edge_index)
            spatial_embeddings.append(node_emb)
        
        spatial_embeddings = torch.stack(spatial_embeddings)
        spatial_embeddings = spatial_embeddings.reshape(batch_size, seq_len, num_nodes, -1)
        
        temporal_input = spatial_embeddings.mean(dim=2)
        
        if temporal_sequence_lengths is not None:
            packed_input = nn.utils.rnn.pack_padded_sequence(
                temporal_input, temporal_sequence_lengths.cpu(),
                batch_first=True, enforce_sorted=False
            )
            packed_output, hidden = self.temporal_gru(packed_input)
            temporal_output, _ = nn.utils.rnn.pad_packed_sequence(
                packed_output, batch_first=True
            )
        else:
            temporal_output, hidden = self.temporal_gru(temporal_input)
        
        if self.use_attention:
            attn_output, _ = self.temporal_attention(
                temporal_output.transpose(0, 1),
                temporal_output.transpose(0, 1),
                temporal_output.transpose(0, 1)
            )
            temporal_output = attn_output.transpose(0, 1)
        
        output = self.output_projection(temporal_output)
        
        return output


class SpatioTemporalGCN(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout_rate: float = 0.1,
        use_attention: bool = True,
        use_spatiotemporal_fusion: bool = True,
        gcn_type: str = "GCNConv"
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.use_attention = use_attention
        self.use_spatiotemporal_fusion = use_spatiotemporal_fusion
        
        self.spatial_gcn = SpatialGCN(
            input_dim, hidden_dim, hidden_dim,
            num_layers, dropout_rate, use_attention, gcn_type
        )
        
        self.temporal_conv = nn.ModuleList([
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dilation=2**i)
            for i in range(3)
        ])
        
        if use_spatiotemporal_fusion:
            self.fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid()
            )
            self.fusion_output = nn.Linear(hidden_dim * 2, hidden_dim)
        
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        
        if use_attention:
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=4,
                dropout=dropout_rate
            )
    
    def forward(
        self,
        x: torch.Tensor,
        spatial_edge_index: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, num_nodes, feat_dim = x.shape
        
        x_reshaped = x.reshape(batch_size * seq_len, num_nodes, feat_dim)
        
        spatial_embeddings = []
        for i in range(batch_size * seq_len):
            node_emb = self.spatial_gcn(x_reshaped[i], spatial_edge_index)
            spatial_embeddings.append(node_emb)
        
        spatial_embeddings = torch.stack(spatial_embeddings)
        spatial_embeddings = spatial_embeddings.reshape(batch_size, seq_len, num_nodes, -1)
        
        spatial_aggregated = spatial_embeddings.mean(dim=2)
        
        temporal_input = spatial_aggregated.transpose(1, 2)
        
        temporal_outs = []
        for conv in self.temporal_conv:
            temporal_out = F.relu(conv(temporal_input))
            temporal_outs.append(temporal_out)
        
        temporal_embeddings = torch.stack(temporal_outs, dim=-1).mean(dim=-1)
        temporal_embeddings = temporal_embeddings.transpose(1, 2)
        
        if self.use_spatiotemporal_fusion:
            fusion_input = torch.cat([spatial_aggregated, temporal_embeddings], dim=-1)
            fusion_gate = self.fusion_gate(fusion_input)
            
            fused = fusion_gate * spatial_aggregated + (1 - fusion_gate) * temporal_embeddings
            fused = torch.cat([spatial_aggregated, temporal_embeddings], dim=-1)
            fused = self.fusion_output(fused)
        else:
            fused = spatial_aggregated + temporal_embeddings
        
        if self.use_attention:
            attn_output, attn_weights = self.cross_attention(
                fused.transpose(0, 1),
                fused.transpose(0, 1),
                fused.transpose(0, 1)
            )
            fused = attn_output.transpose(0, 1)
        
        output = self.output_projection(fused)
        
        return output, spatial_embeddings


class AttentionMechanism(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout_rate)
        )
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_output, attn_weights = self.multihead_attn(
            query, key, value,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask
        )
        
        x = self.norm1(query + attn_output)
        
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        
        return x, attn_weights
