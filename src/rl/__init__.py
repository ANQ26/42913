import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
from typing import Optional, Tuple, List, Dict, Any, Union
from dataclasses import dataclass
import numpy as np
import random
from collections import deque
import copy


@dataclass
class Transition:
    state: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    next_state: torch.Tensor
    done: torch.Tensor
    info: Optional[Dict[str, Any]] = None


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        device: str = "cpu"
    ):
        self.capacity = capacity
        self.device = device
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
        info: Optional[Dict[str, Any]] = None
    ) -> None:
        transition = Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            info=info
        )
        self.buffer.append(transition)
    
    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buffer, batch_size)
    
    def sample_tensor(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        transitions = self.sample(batch_size)
        
        states = torch.stack([t.state for t in transitions]).to(self.device)
        actions = torch.stack([t.action for t in transitions]).to(self.device)
        rewards = torch.stack([t.reward for t in transitions]).to(self.device)
        next_states = torch.stack([t.next_state for t in transitions]).to(self.device)
        dones = torch.stack([t.done for t in transitions]).to(self.device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        epsilon: float = 1e-6,
        device: str = "cpu"
    ):
        super().__init__(capacity, device)
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        
        self.priorities = deque(maxlen=capacity)
        self.max_priority = 1.0
    
    def push(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
        info: Optional[Dict[str, Any]] = None
    ) -> None:
        super().push(state, action, reward, next_state, done, info)
        self.priorities.append(self.max_priority)
    
    def sample(self, batch_size: int) -> Tuple[List[Transition], torch.Tensor, torch.Tensor]:
        priorities = np.array(self.priorities)
        probs = priorities ** self.alpha
        probs = probs / probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        transitions = [self.buffer[idx] for idx in indices]
        
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()
        weights = torch.FloatTensor(weights).to(self.device)
        
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return transitions, indices, weights
    
    def sample_tensor(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        transitions, indices, weights = self.sample(batch_size)
        
        states = torch.stack([t.state for t in transitions]).to(self.device)
        actions = torch.stack([t.action for t in transitions]).to(self.device)
        rewards = torch.stack([t.reward for t in transitions]).to(self.device)
        next_states = torch.stack([t.next_state for t in transitions]).to(self.device)
        dones = torch.stack([t.done for t in transitions]).to(self.device)
        
        return states, actions, rewards, next_states, dones, weights, indices
    
    def update_priorities(self, indices: torch.Tensor, priorities: torch.Tensor) -> None:
        for idx, priority in zip(indices, priorities):
            priority_val = priority.item()
            self.priorities[idx] = priority_val
            if priority_val > self.max_priority:
                self.max_priority = priority_val


class QNetwork(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = None,
        dueling: bool = True,
        dropout_rate: float = 0.1
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.dueling = dueling
        
        if hidden_dims is None:
            hidden_dims = [256, 256]
        
        self.feature_extractor = nn.Sequential()
        prev_dim = state_dim
        for i, hidden_dim in enumerate(hidden_dims):
            self.feature_extractor.add_module(f'linear_{i}', nn.Linear(prev_dim, hidden_dim))
            self.feature_extractor.add_module(f'norm_{i}', nn.LayerNorm(hidden_dim))
            self.feature_extractor.add_module(f'relu_{i}', nn.ReLU())
            self.feature_extractor.add_module(f'dropout_{i}', nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        if dueling:
            self.value_stream = nn.Sequential(
                nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
                nn.ReLU(),
                nn.Linear(hidden_dims[-1] // 2, 1)
            )
            self.advantage_stream = nn.Sequential(
                nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
                nn.ReLU(),
                nn.Linear(hidden_dims[-1] // 2, action_dim)
            )
        else:
            self.output_layer = nn.Linear(hidden_dims[-1], action_dim)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(state)
        
        if self.dueling:
            value = self.value_stream(features)
            advantage = self.advantage_stream(features)
            q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        else:
            q_values = self.output_layer(features)
        
        return q_values


class ActorCritic(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = None,
        continuous: bool = False,
        action_scale: float = 1.0
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.continuous = continuous
        self.action_scale = action_scale
        
        if hidden_dims is None:
            hidden_dims = [256, 256]
        
        self.actor = self._build_mlp(state_dim, action_dim * 2 if continuous else action_dim, hidden_dims)
        self.critic = self._build_mlp(state_dim, 1, hidden_dims)
        
        if continuous:
            self.log_std = nn.Parameter(torch.zeros(1, action_dim))
    
    def _build_mlp(self, input_dim: int, output_dim: int, hidden_dims: List[int]) -> nn.Sequential:
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        return nn.Sequential(*layers)
    
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.continuous:
            mean = self.actor(state)
            log_std = self.log_std.expand_as(mean)
            std = torch.exp(log_std)
            
            dist = Normal(mean, std)
            
            if deterministic:
                action = mean
            else:
                action = dist.rsample()
            
            log_prob = dist.log_prob(action).sum(dim=-1)
            
            action = torch.tanh(action) * self.action_scale
        else:
            logits = self.actor(state)
            dist = Categorical(logits=logits)
            
            if deterministic:
                action = logits.argmax(dim=-1)
            else:
                action = dist.sample()
            
            log_prob = dist.log_prob(action)
        
        return action, log_prob
    
    def evaluate(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value = self.critic(state)
        
        if self.continuous:
            mean = self.actor(state)
            log_std = self.log_std.expand_as(mean)
            std = torch.exp(log_std)
            
            dist = Normal(mean, std)
            
            action_clamped = torch.clamp(action / self.action_scale, -0.999, 0.999)
            action_unclamped = 0.5 * torch.log((1 + action_clamped) / (1 - action_clamped))
            
            log_prob = dist.log_prob(action_unclamped).sum(dim=-1)
            log_prob -= torch.log(1 - action_clamped.pow(2) + 1e-6).sum(dim=-1)
            
            entropy = dist.entropy().sum(dim=-1)
        else:
            logits = self.actor(state)
            dist = Categorical(logits=logits)
            
            log_prob = dist.log_prob(action.squeeze(-1))
            entropy = dist.entropy()
        
        return value.squeeze(-1), log_prob, entropy


class SACActor(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = None,
        action_scale: float = 1.0
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_scale = action_scale
        
        if hidden_dims is None:
            hidden_dims = [256, 256]
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        self.mean_layer = nn.Linear(hidden_dims[-1], action_dim)
        self.log_std_layer = nn.Linear(hidden_dims[-1], action_dim)
        
        self.LOG_STD_MAX = 2
        self.LOG_STD_MIN = -20
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.feature_extractor(state)
        mean = self.mean_layer(features)
        log_std = self.log_std_layer(features)
        
        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std)
        
        return mean, std
    
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
        with_logprob: bool = True
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        mean, std = self.forward(state)
        
        if deterministic:
            action = torch.tanh(mean) * self.action_scale
            if with_logprob:
                return action, None
            return action
        
        dist = Normal(mean, std)
        x_t = dist.rsample()
        
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale
        
        if with_logprob:
            log_prob = dist.log_prob(x_t)
            log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
            log_prob = log_prob.sum(1, keepdim=True)
            
            return action, log_prob
        
        return action


class SACCritic(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = None
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 256]
        
        self.q1 = self._build_mlp(state_dim + action_dim, 1, hidden_dims)
        self.q2 = self._build_mlp(state_dim + action_dim, 1, hidden_dims)
    
    def _build_mlp(self, input_dim: int, output_dim: int, hidden_dims: List[int]) -> nn.Sequential:
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        return nn.Sequential(*layers)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_input = torch.cat([state, action], dim=-1)
        q1 = self.q1(q_input)
        q2 = self.q2(q_input)
        return q1, q2


class Agent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: str = "cpu",
        **kwargs
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.total_steps = 0
    
    def select_action(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        raise NotImplementedError
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        raise NotImplementedError
    
    def save(self, path: str) -> None:
        raise NotImplementedError
    
    def load(self, path: str) -> None:
        raise NotImplementedError


class DQNAgent(Agent):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: str = "cpu",
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 10000,
        double_q: bool = True,
        dueling: bool = True,
        prioritized_replay: bool = True,
        **kwargs
    ):
        super().__init__(state_dim, action_dim, device)
        
        self.gamma = gamma
        self.tau = tau
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.double_q = double_q
        self.dueling = dueling
        self.prioritized_replay = prioritized_replay
        
        self.q_network = QNetwork(state_dim, action_dim, dueling=dueling).to(device)
        self.target_network = QNetwork(state_dim, action_dim, dueling=dueling).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        self.epsilon = epsilon_start
    
    def select_action(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        if not deterministic and random.random() < self.epsilon:
            action = torch.tensor([random.randrange(self.action_dim)], device=self.device)
        else:
            with torch.no_grad():
                q_values = self.q_network(state.unsqueeze(0).to(self.device))
                action = q_values.argmax(dim=-1)
        
        self.total_steps += 1
        self.epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-1. * self.total_steps / self.epsilon_decay)
        
        return action
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        states = batch['states']
        actions = batch['actions']
        rewards = batch['rewards']
        next_states = batch['next_states']
        dones = batch['dones']
        weights = batch.get('weights', None)
        
        with torch.no_grad():
            if self.double_q:
                next_actions = self.q_network(next_states).argmax(dim=-1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                next_q_values = self.target_network(next_states).max(dim=-1, keepdim=True)[0]
            
            target_q_values = rewards + (1 - dones.float()) * self.gamma * next_q_values
        
        current_q_values = self.q_network(states).gather(1, actions.long())
        
        if weights is not None:
            td_errors = torch.abs(target_q_values - current_q_values).squeeze(1)
            loss = (weights * F.mse_loss(current_q_values, target_q_values, reduction='none')).mean()
        else:
            loss = F.mse_loss(current_q_values, target_q_values)
            td_errors = None
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self._soft_update_target_network()
        
        return {
            'loss': loss.item(),
            'td_errors': td_errors
        }
    
    def _soft_update_target_network(self):
        for param, target_param in zip(self.q_network.parameters(), self.target_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, path: str) -> None:
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'total_steps': self.total_steps
        }, path)
    
    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.total_steps = checkpoint['total_steps']


class PPOAgent(Agent):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: str = "cpu",
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        clip_range_vf: Optional[float] = None,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        continuous: bool = False,
        **kwargs
    ):
        super().__init__(state_dim, action_dim, device)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.clip_range_vf = clip_range_vf
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.continuous = continuous
        
        self.actor_critic = ActorCritic(
            state_dim, action_dim, continuous=continuous
        ).to(device)
        
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
    
    def select_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            state = state.unsqueeze(0).to(self.device)
            action, log_prob = self.actor_critic.get_action(state, deterministic)
            value = self.actor_critic.critic(state)
        
        self.total_steps += 1
        
        return action.squeeze(0), log_prob.squeeze(0), value.squeeze(0)
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        states = batch['states']
        actions = batch['actions']
        old_log_probs = batch['old_log_probs']
        advantages = batch['advantages']
        returns = batch['returns']
        old_values = batch.get('old_values', None)
        
        epoch_losses = {'policy_loss': [], 'value_loss': [], 'entropy_loss': [], 'total_loss': []}
        
        for _ in range(self.n_epochs):
            values, log_probs, entropies = self.actor_critic.evaluate(states, actions)
            
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            if self.clip_range_vf is not None and old_values is not None:
                value_pred_clipped = old_values + torch.clamp(
                    values - old_values, -self.clip_range_vf, self.clip_range_vf
                )
                value_losses = (values - returns) ** 2
                value_losses_clipped = (value_pred_clipped - returns) ** 2
                value_loss = 0.5 * torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = 0.5 * F.mse_loss(values, returns)
            
            entropy_loss = -entropies.mean()
            
            total_loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss
            
            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            epoch_losses['policy_loss'].append(policy_loss.item())
            epoch_losses['value_loss'].append(value_loss.item())
            epoch_losses['entropy_loss'].append(entropy_loss.item())
            epoch_losses['total_loss'].append(total_loss.item())
        
        return {k: np.mean(v) for k, v in epoch_losses.items()}
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t].float()
                next_val = next_value
            else:
                next_non_terminal = 1.0 - dones[t].float()
                next_val = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae
        
        returns = advantages + values
        
        return advantages, returns
    
    def save(self, path: str) -> None:
        torch.save({
            'actor_critic': self.actor_critic.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'total_steps': self.total_steps
        }, path)
    
    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(checkpoint['actor_critic'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.total_steps = checkpoint['total_steps']


class SACAgent(Agent):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: str = "cpu",
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        target_entropy: Optional[float] = None,
        autotune_alpha: bool = True,
        **kwargs
    ):
        super().__init__(state_dim, action_dim, device)
        
        self.gamma = gamma
        self.tau = tau
        self.autotune_alpha = autotune_alpha
        
        self.actor = SACActor(state_dim, action_dim).to(device)
        self.critic = SACCritic(state_dim, action_dim).to(device)
        self.critic_target = SACCritic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)
        
        if target_entropy is None:
            target_entropy = -np.prod(action_dim)
        self.target_entropy = target_entropy
        
        if autotune_alpha:
            self.log_alpha = torch.tensor(np.log(alpha), requires_grad=True, device=device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=learning_rate)
            self.alpha = self.log_alpha.exp()
        else:
            self.alpha = torch.tensor(alpha, device=device)
            self.log_alpha = None
            self.alpha_optimizer = None
    
    def select_action(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        with torch.no_grad():
            state = state.unsqueeze(0).to(self.device)
            action, _ = self.actor.get_action(state, deterministic, with_logprob=True)
        
        self.total_steps += 1
        
        return action.squeeze(0)
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        states = batch['states']
        actions = batch['actions']
        rewards = batch['rewards']
        next_states = batch['next_states']
        dones = batch['dones']
        
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.get_action(next_states, deterministic=False, with_logprob=True)
            
            target_q1, target_q2 = self.critic_target(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
            
            target_q = rewards + (1 - dones.float()) * self.gamma * target_q
        
        current_q1, current_q2 = self.critic(states, actions)
        
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        for param in self.critic.parameters():
            param.requires_grad = False
        
        actions_new, log_probs_new = self.actor.get_action(states, deterministic=False, with_logprob=True)
        q1_new, q2_new = self.critic(states, actions_new)
        q_new = torch.min(q1_new, q2_new)
        
        actor_loss = (self.alpha * log_probs_new - q_new).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        for param in self.critic.parameters():
            param.requires_grad = True
        
        if self.autotune_alpha:
            alpha_loss = -(self.log_alpha * (log_probs_new + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            
            self.alpha = self.log_alpha.exp()
        
        self._soft_update_target_network()
        
        losses = {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item()
        }
        
        if self.autotune_alpha:
            losses['alpha_loss'] = alpha_loss.item()
            losses['alpha'] = self.alpha.item()
        
        return losses
    
    def _soft_update_target_network(self):
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, path: str) -> None:
        checkpoint = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'alpha': self.alpha
        }
        
        if self.autotune_alpha:
            checkpoint['log_alpha'] = self.log_alpha
            checkpoint['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        
        torch.save(checkpoint, path)
    
    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.total_steps = checkpoint['total_steps']
        self.alpha = checkpoint['alpha']
        
        if self.autotune_alpha and 'log_alpha' in checkpoint:
            self.log_alpha = checkpoint['log_alpha']
            self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])


class Environment:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_steps: int = 1000,
        device: str = "cpu"
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_steps = max_steps
        self.device = device
        
        self.current_step = 0
        self.current_state = None
    
    def reset(self) -> torch.Tensor:
        raise NotImplementedError
    
    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        raise NotImplementedError
    
    def render(self) -> None:
        pass
    
    def close(self) -> None:
        pass


class BehaviorRecommendationEnv(Environment):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        num_recommendations: int = 5,
        max_steps: int = 100,
        device: str = "cpu"
    ):
        super().__init__(state_dim, action_dim, max_steps, device)
        
        self.num_recommendations = num_recommendations
        
        self.user_preference = None
        self.context_state = None
        
        self.reward_weights = {
            'relevance': 1.0,
            'diversity': 0.1,
            'novelty': 0.05,
            'engagement': 0.5
        }
    
    def reset(self) -> torch.Tensor:
        self.current_step = 0
        
        self.user_preference = torch.rand(self.state_dim, device=self.device)
        self.context_state = torch.rand(self.state_dim, device=self.device)
        
        self.current_state = torch.cat([self.user_preference, self.context_state])[:self.state_dim]
        
        return self.current_state
    
    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, float, bool, Dict[str, Any]]:
        self.current_step += 1
        
        reward = self._compute_reward(action)
        
        self.context_state = self._update_context(action)
        
        self.current_state = torch.cat([self.user_preference, self.context_state])[:self.state_dim]
        
        done = self.current_step >= self.max_steps
        
        info = {
            'step': self.current_step,
            'action': action.cpu().numpy(),
            'reward_components': self._get_reward_components(action)
        }
        
        return self.current_state, reward, done, info
    
    def _compute_reward(self, action: torch.Tensor) -> float:
        reward_components = self._get_reward_components(action)
        
        total_reward = sum(
            self.reward_weights[key] * value
            for key, value in reward_components.items()
        )
        
        return total_reward
    
    def _get_reward_components(self, action: torch.Tensor) -> Dict[str, float]:
        action_probs = F.softmax(action.float(), dim=0)
        
        relevance = torch.dot(action_probs, self.user_preference[:len(action_probs)]).item()
        
        entropy = -torch.sum(action_probs * torch.log(action_probs + 1e-10)).item()
        diversity = entropy / np.log(self.action_dim)
        
        novelty = torch.rand(1).item()
        
        engagement = torch.sigmoid(torch.dot(action_probs, self.context_state[:len(action_probs)])).item()
        
        return {
            'relevance': relevance,
            'diversity': diversity,
            'novelty': novelty,
            'engagement': engagement
        }
    
    def _update_context(self, action: torch.Tensor) -> torch.Tensor:
        action_probs = F.softmax(action.float(), dim=0)
        
        noise = torch.randn_like(self.context_state) * 0.1
        
        updated_context = 0.9 * self.context_state + 0.1 * torch.cat([
            action_probs,
            torch.zeros(self.state_dim - len(action_probs), device=self.device)
        ]) + noise
        
        return torch.clip(updated_context, 0, 1)
