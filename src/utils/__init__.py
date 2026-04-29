import torch
import torch.nn as nn
import numpy as np
import json
import logging
import os
from datetime import datetime
from typing import Optional, Dict, Any, List, Union, Callable
from dataclasses import dataclass, asdict
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


class Logger:
    def __init__(
        self,
        log_dir: str,
        experiment_name: str = None,
        use_tensorboard: bool = False,
        log_level: int = logging.INFO
    ):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.use_tensorboard = use_tensorboard
        
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(self.experiment_name)
        self.logger.setLevel(log_level)
        
        if not self.logger.handlers:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(log_level)
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
            
            log_file = self.log_dir / f"{self.experiment_name}.log"
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(log_level)
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
        
        self.metrics_history = {}
        self.tensorboard_writer = None
        
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tensorboard_writer = SummaryWriter(
                    log_dir=self.log_dir / self.experiment_name
                )
            except ImportError:
                self.logger.warning("TensorBoard not available. Install with 'pip install tensorboard'")
    
    def log(self, level: str, message: str, **kwargs):
        log_method = getattr(self.logger, level.lower(), self.logger.info)
        log_message = message
        if kwargs:
            log_message += f" | {json.dumps(kwargs, default=str)}"
        log_method(log_message)
    
    def info(self, message: str, **kwargs):
        self.log('INFO', message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        self.log('DEBUG', message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        self.log('WARNING', message, **kwargs)
    
    def error(self, message: str, **kwargs):
        self.log('ERROR', message, **kwargs)
    
    def log_metric(self, metric_name: str, value: float, step: int = None):
        if metric_name not in self.metrics_history:
            self.metrics_history[metric_name] = []
        
        record = {'value': value, 'step': step or len(self.metrics_history[metric_name])}
        self.metrics_history[metric_name].append(record)
        
        if self.tensorboard_writer:
            self.tensorboard_writer.add_scalar(metric_name, value, step)
        
        self.info(f"Metric: {metric_name} = {value:.4f}", step=step)
    
    def log_metrics(self, metrics: Dict[str, float], step: int = None):
        for name, value in metrics.items():
            self.log_metric(name, value, step)
    
    def log_histogram(self, name: str, values: Union[torch.Tensor, np.ndarray], step: int = None):
        if isinstance(values, torch.Tensor):
            values = values.cpu().numpy()
        
        if self.tensorboard_writer:
            self.tensorboard_writer.add_histogram(name, values, step)
        
        stats = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values))
        }
        self.info(f"Histogram: {name}", **stats)
    
    def log_text(self, tag: str, text: str, step: int = None):
        if self.tensorboard_writer:
            self.tensorboard_writer.add_text(tag, text, step)
        
        self.info(f"Text [{tag}]: {text[:200] if len(text) > 200 else text}")
    
    def save_metrics(self, filename: str = None):
        if filename is None:
            filename = f"{self.experiment_name}_metrics.json"
        
        filepath = self.log_dir / filename
        with open(filepath, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        
        self.info(f"Metrics saved to {filepath}")
    
    def close(self):
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        self.save_metrics()


@dataclass
class EpisodeMetrics:
    episode: int
    total_reward: float
    avg_reward: float
    steps: int
    epsilon: float = 0.0
    loss: float = 0.0
    additional: Dict[str, float] = None


class Metrics:
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_losses = []
        self.episode_epsilons = []
        
        self.reward_window = []
        self.loss_window = []
        
        self.best_reward = float('-inf')
        self.best_episode = -1
    
    def update(
        self,
        episode: int,
        total_reward: float,
        steps: int,
        loss: float = 0.0,
        epsilon: float = 0.0,
        **kwargs
    ):
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(steps)
        self.episode_losses.append(loss)
        self.episode_epsilons.append(epsilon)
        
        self.reward_window.append(total_reward)
        self.loss_window.append(loss)
        
        if len(self.reward_window) > self.window_size:
            self.reward_window.pop(0)
            self.loss_window.pop(0)
        
        if total_reward > self.best_reward:
            self.best_reward = total_reward
            self.best_episode = episode
    
    def get_running_stats(self) -> Dict[str, float]:
        if not self.reward_window:
            return {}
        
        rewards = np.array(self.reward_window)
        losses = np.array(self.loss_window)
        
        return {
            'reward_mean': float(np.mean(rewards)),
            'reward_std': float(np.std(rewards)),
            'reward_min': float(np.min(rewards)),
            'reward_max': float(np.max(rewards)),
            'loss_mean': float(np.mean(losses)),
            'loss_std': float(np.std(losses)),
            'best_reward': self.best_reward,
            'best_episode': self.best_episode
        }
    
    def get_episode_metrics(self, episode: int) -> EpisodeMetrics:
        if episode < len(self.episode_rewards):
            return EpisodeMetrics(
                episode=episode + 1,
                total_reward=self.episode_rewards[episode],
                avg_reward=np.mean(self.reward_window) if self.reward_window else 0.0,
                steps=self.episode_lengths[episode],
                epsilon=self.episode_epsilons[episode] if episode < len(self.episode_epsilons) else 0.0,
                loss=self.episode_losses[episode] if episode < len(self.episode_losses) else 0.0
            )
        return EpisodeMetrics(episode=0, total_reward=0.0, avg_reward=0.0, steps=0)
    
    def plot_training_curves(self, save_path: str = None):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        ax = axes[0, 0]
        ax.plot(self.episode_rewards, label='Episode Reward', alpha=0.6)
        if len(self.episode_rewards) >= self.window_size:
            smooth_rewards = np.convolve(
                self.episode_rewards,
                np.ones(self.window_size) / self.window_size,
                mode='valid'
            )
            ax.plot(
                range(self.window_size - 1, len(self.episode_rewards)),
                smooth_rewards,
                label=f'Smoothed ({self.window_size})',
                linewidth=2
            )
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Training Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[0, 1]
        ax.plot(self.episode_lengths, label='Episode Length', alpha=0.6)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps')
        ax.set_title('Episode Lengths')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[1, 0]
        ax.plot(self.episode_losses, label='Loss', alpha=0.6)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        ax = axes[1, 1]
        if self.episode_epsilons:
            ax.plot(self.episode_epsilons, label='Epsilon', color='orange')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Epsilon')
        ax.set_title('Exploration Rate')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


class Visualizer:
    def __init__(self, figsize: tuple = (12, 8), style: str = 'seaborn'):
        self.figsize = figsize
        self.style = style
        plt.style.use(style)
    
    def plot_trajectory(self, locations: np.ndarray, save_path: str = None):
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(locations[:, 0], locations[:, 1], 'b-', alpha=0.7, label='Path')
        ax.scatter(locations[:, 0], locations[:, 1], c=range(len(locations)), cmap='viridis', s=50)
        
        ax.scatter(locations[0, 0], locations[0, 1], c='green', s=200, marker='*', label='Start')
        ax.scatter(locations[-1, 0], locations[-1, 1], c='red', s=200, marker='*', label='End')
        
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_title('Trajectory Visualization')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_heatmap(self, data: np.ndarray, title: str = 'Heatmap', save_path: str = None):
        fig, ax = plt.subplots(figsize=self.figsize)
        
        sns.heatmap(data, ax=ax, cmap='viridis', annot=False, cbar=True)
        
        ax.set_title(title)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_attention_weights(self, attention_weights: np.ndarray, save_path: str = None):
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if attention_weights.ndim == 3:
            attention_weights = attention_weights.mean(axis=0)
        
        im = ax.imshow(attention_weights, cmap='hot', aspect='auto')
        plt.colorbar(im, ax=ax)
        
        ax.set_xlabel('Key Position')
        ax.set_ylabel('Query Position')
        ax.set_title('Attention Weights Visualization')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_latent_space(
        self,
        latent_vectors: np.ndarray,
        labels: np.ndarray = None,
        title: str = 'Latent Space Visualization',
        save_path: str = None
    ):
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        pca = PCA(n_components=2)
        latent_pca = pca.fit_transform(latent_vectors)
        
        ax = axes[0]
        if labels is not None:
            scatter = ax.scatter(latent_pca[:, 0], latent_pca[:, 1], c=labels, cmap='tab10', alpha=0.7)
            plt.colorbar(scatter, ax=ax)
        else:
            ax.scatter(latent_pca[:, 0], latent_pca[:, 1], alpha=0.7)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax.set_title('PCA Visualization')
        ax.grid(True, alpha=0.3)
        
        tsne = TSNE(n_components=2, perplexity=min(30, len(latent_vectors) - 1), random_state=42)
        latent_tsne = tsne.fit_transform(latent_vectors)
        
        ax = axes[1]
        if labels is not None:
            scatter = ax.scatter(latent_tsne[:, 0], latent_tsne[:, 1], c=labels, cmap='tab10', alpha=0.7)
            plt.colorbar(scatter, ax=ax)
        else:
            ax.scatter(latent_tsne[:, 0], latent_tsne[:, 1], alpha=0.7)
        ax.set_xlabel('t-SNE 1')
        ax.set_ylabel('t-SNE 2')
        ax.set_title('t-SNE Visualization')
        ax.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def plot_recommendation_scores(
        self,
        recommendations: List[Dict],
        save_path: str = None
    ):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        ids = [r.get('id', i) for i, r in enumerate(recommendations)]
        scores = [r.get('score', 0.0) for r in recommendations]
        relevance = [r.get('relevance', 0.0) for r in recommendations]
        novelty = [r.get('novelty', 0.0) for r in recommendations]
        diversity = [r.get('diversity', 0.0) for r in recommendations]
        
        ax = axes[0, 0]
        x = range(len(ids))
        ax.bar(x, scores, color='steelblue', alpha=0.7)
        ax.set_xlabel('Recommendation Index')
        ax.set_ylabel('Total Score')
        ax.set_title('Recommendation Scores')
        ax.set_xticks(x)
        ax.set_xticklabels(ids, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')
        
        ax = axes[0, 1]
        ax.bar(x, relevance, color='green', alpha=0.7, label='Relevance')
        ax.bar(x, novelty, bottom=relevance, color='orange', alpha=0.7, label='Novelty')
        ax.bar(x, diversity, bottom=[r + n for r, n in zip(relevance, novelty)], color='red', alpha=0.7, label='Diversity')
        ax.set_xlabel('Recommendation Index')
        ax.set_ylabel('Score')
        ax.set_title('Component Breakdown')
        ax.set_xticks(x)
        ax.set_xticklabels(ids, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        ax = axes[1, 0]
        components = ['Relevance', 'Novelty', 'Diversity']
        avg_values = [np.mean(relevance), np.mean(novelty), np.mean(diversity)]
        colors = ['green', 'orange', 'red']
        ax.pie(avg_values, labels=components, colors=colors, autopct='%1.1f%%', startangle=90)
        ax.set_title('Average Component Contribution')
        ax.axis('equal')
        
        ax = axes[1, 1]
        types = [r.get('type', 'unknown') for r in recommendations]
        type_counts = {}
        for t in types:
            type_counts[t] = type_counts.get(t, 0) + 1
        
        ax.bar(type_counts.keys(), type_counts.values(), color='purple', alpha=0.7)
        ax.set_xlabel('Recommendation Type')
        ax.set_ylabel('Count')
        ax.set_title('Recommendation Type Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()


class CheckpointManager:
    def __init__(
        self,
        checkpoint_dir: str,
        max_checkpoints: int = 5,
        save_best_only: bool = False,
        metric_name: str = 'reward'
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_checkpoints = max_checkpoints
        self.save_best_only = save_best_only
        self.metric_name = metric_name
        
        self.checkpoints = []
        self.best_metric = float('-inf')
        self.best_checkpoint = None
    
    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer = None,
        step: int = 0,
        metrics: Dict[str, float] = None,
        **kwargs
    ):
        metrics = metrics or {}
        metric_value = metrics.get(self.metric_name, 0.0)
        
        if self.save_best_only:
            if metric_value <= self.best_metric and self.best_checkpoint is not None:
                return
            
            if self.best_checkpoint is not None:
                old_path = self.checkpoint_dir / self.best_checkpoint
                if old_path.exists():
                    old_path.unlink()
        
        checkpoint_name = f"checkpoint_step_{step}_metric_{metric_value:.4f}.pt"
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        
        checkpoint = {
            'step': step,
            'model_state_dict': model.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        for key, value in kwargs.items():
            if hasattr(value, 'state_dict'):
                checkpoint[f'{key}_state_dict'] = value.state_dict()
            else:
                checkpoint[key] = value
        
        torch.save(checkpoint, checkpoint_path)
        
        if self.save_best_only:
            self.best_metric = metric_value
            self.best_checkpoint = checkpoint_name
        else:
            self.checkpoints.append(checkpoint_name)
            
            if len(self.checkpoints) > self.max_checkpoints:
                old_checkpoint = self.checkpoints.pop(0)
                old_path = self.checkpoint_dir / old_checkpoint
                if old_path.exists():
                    old_path.unlink()
    
    def load(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer = None,
        checkpoint_path: str = None,
        load_best: bool = False
    ) -> Dict:
        if checkpoint_path is None:
            if load_best and self.best_checkpoint:
                checkpoint_path = self.checkpoint_dir / self.best_checkpoint
            elif self.checkpoints:
                checkpoint_path = self.checkpoint_dir / self.checkpoints[-1]
            else:
                checkpoints = list(self.checkpoint_dir.glob("checkpoint_*.pt"))
                if not checkpoints:
                    raise FileNotFoundError("No checkpoints found")
                checkpoint_path = max(checkpoints, key=os.path.getctime)
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint
    
    def get_latest_checkpoint(self) -> Optional[Path]:
        if self.checkpoints:
            return self.checkpoint_dir / self.checkpoints[-1]
        
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_*.pt"))
        if checkpoints:
            return max(checkpoints, key=os.path.getctime)
        
        return None
    
    def list_checkpoints(self) -> List[str]:
        return self.checkpoints.copy()


class EarlyStopping:
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-4,
        mode: str = 'max',
        verbose: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.is_better = lambda score, best: score < best - min_delta
        else:
            self.is_better = lambda score, best: score > best + min_delta
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            if self.verbose:
                print(f"EarlyStopping: New best score: {score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: Counter {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print("EarlyStopping: Early stopping triggered!")
        
        return self.early_stop
    
    def reset(self):
        self.counter = 0
        self.best_score = None
        self.early_stop = False
