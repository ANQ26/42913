import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict
import numpy as np


class VariationalAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: List[int] = None,
        dropout_rate: float = 0.1,
        beta: float = 1.0
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims if hidden_dims is not None else [256, 128]
        self.dropout_rate = dropout_rate
        self.beta = beta
        
        self.encoder = self._build_encoder()
        self.fc_mu = nn.Linear(self.hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dims[-1], latent_dim)
        
        self.decoder = self._build_decoder()
        self.fc_output = nn.Linear(self.hidden_dims[0], input_dim)
    
    def _build_encoder(self) -> nn.Sequential:
        layers = []
        prev_dim = self.input_dim
        
        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(self.dropout_rate)
            ])
            prev_dim = hidden_dim
        
        return nn.Sequential(*layers)
    
    def _build_decoder(self) -> nn.Sequential:
        layers = []
        prev_dim = self.latent_dim
        
        for hidden_dim in reversed(self.hidden_dims):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.LeakyReLU(negative_slope=0.2),
                nn.Dropout(self.dropout_rate)
            ])
            prev_dim = hidden_dim
        
        return nn.Sequential(*layers)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder(z)
        x_recon = self.fc_output(h)
        return x_recon
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z
    
    def compute_loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        
        kl_divergence = -0.5 * torch.sum(
            1 + logvar - mu.pow(2) - logvar.exp(),
            dim=-1
        ).mean()
        
        total_loss = recon_loss + self.beta * kl_divergence
        
        return {
            'total_loss': total_loss,
            'recon_loss': recon_loss,
            'kl_loss': kl_divergence
        }


class ContrastiveLearning(nn.Module):
    def __init__(
        self,
        input_dim: int,
        projection_dim: int = 128,
        temperature: float = 0.5,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.projection_dim = projection_dim
        self.temperature = temperature
        self.dropout_rate = dropout_rate
        
        self.projector = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(input_dim, projection_dim)
        )
        
        self.predictor = nn.Sequential(
            nn.Linear(projection_dim, projection_dim // 2),
            nn.LayerNorm(projection_dim // 2),
            nn.ReLU(),
            nn.Linear(projection_dim // 2, projection_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.projector(x)
        return z
    
    def project_with_predictor(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.projector(x)
        p = self.predictor(z)
        return z, p
    
    def compute_contrastive_loss(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        negative_samples: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        
        batch_size = z1.shape[0]
        
        if negative_samples is None:
            sim_matrix = torch.matmul(z1, z2.T)
            
            mask = torch.eye(batch_size, device=z1.device).bool()
            
            pos_sim = sim_matrix[mask].view(batch_size, 1)
            neg_sim = sim_matrix[~mask].view(batch_size, -1)
            
            logits = torch.cat([pos_sim, neg_sim], dim=1)
            logits = logits / self.temperature
            
            labels = torch.zeros(batch_size, device=z1.device, dtype=torch.long)
            loss = F.cross_entropy(logits, labels)
        else:
            negative_samples = F.normalize(negative_samples, dim=-1)
            
            pos_sim = torch.sum(z1 * z2, dim=-1, keepdim=True)
            neg_sim = torch.matmul(z1, negative_samples.T)
            
            logits = torch.cat([pos_sim, neg_sim], dim=1)
            logits = logits / self.temperature
            
            labels = torch.zeros(batch_size, device=z1.device, dtype=torch.long)
            loss = F.cross_entropy(logits, labels)
        
        return loss
    
    def compute_byol_loss(
        self,
        z1: torch.Tensor,
        p1: torch.Tensor,
        z2: torch.Tensor,
        p2: torch.Tensor
    ) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        p1 = F.normalize(p1, dim=-1)
        p2 = F.normalize(p2, dim=-1)
        
        loss1 = 2 - 2 * (p1 * z2.detach()).sum(dim=-1).mean()
        loss2 = 2 - 2 * (p2 * z1.detach()).sum(dim=-1).mean()
        
        return (loss1 + loss2) / 2


class LatentRepresentation(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 64,
        hidden_dims: List[int] = None,
        use_vae: bool = True,
        use_contrastive: bool = True,
        vae_beta: float = 1.0,
        contrastive_temperature: float = 0.5,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.use_vae = use_vae
        self.use_contrastive = use_contrastive
        
        self.vae = None
        self.contrastive = None
        
        if use_vae:
            self.vae = VariationalAutoencoder(
                input_dim=input_dim,
                latent_dim=latent_dim,
                hidden_dims=hidden_dims,
                dropout_rate=dropout_rate,
                beta=vae_beta
            )
        
        if use_contrastive:
            self.contrastive = ContrastiveLearning(
                input_dim=input_dim if not use_vae else latent_dim,
                projection_dim=latent_dim,
                temperature=contrastive_temperature,
                dropout_rate=dropout_rate
            )
        
        self.output_projection = nn.Linear(
            latent_dim if use_vae else input_dim,
            latent_dim
        )
    
    def forward(
        self,
        x: torch.Tensor,
        x_augmented: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        outputs = {}
        
        if self.use_vae:
            x_recon, mu, logvar, z = self.vae(x)
            outputs.update({
                'x_recon': x_recon,
                'mu': mu,
                'logvar': logvar,
                'z': z
            })
            latent_repr = z
        else:
            latent_repr = x
        
        if self.use_contrastive and x_augmented is not None:
            if self.use_vae:
                z1 = self.vae.encode(x)[0]
                z2 = self.vae.encode(x_augmented)[0]
                proj1 = self.contrastive(z1)
                proj2 = self.contrastive(z2)
            else:
                proj1 = self.contrastive(x)
                proj2 = self.contrastive(x_augmented)
            
            outputs.update({
                'proj1': proj1,
                'proj2': proj2
            })
        
        outputs['latent'] = self.output_projection(latent_repr)
        
        return outputs
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        x: torch.Tensor,
        x_augmented: Optional[torch.Tensor] = None,
        vae_weight: float = 1.0,
        contrastive_weight: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        total_loss = 0.0
        loss_components = {}
        
        if self.use_vae:
            vae_losses = self.vae.compute_loss(
                x, outputs['x_recon'], outputs['mu'], outputs['logvar']
            )
            loss_components.update(vae_losses)
            total_loss = total_loss + vae_weight * vae_losses['total_loss']
        
        if self.use_contrastive and x_augmented is not None:
            contrastive_loss = self.contrastive.compute_contrastive_loss(
                outputs['proj1'], outputs['proj2']
            )
            loss_components['contrastive_loss'] = contrastive_loss
            total_loss = total_loss + contrastive_weight * contrastive_loss
        
        loss_components['total_loss'] = total_loss
        
        return loss_components
