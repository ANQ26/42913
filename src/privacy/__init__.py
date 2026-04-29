import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Tuple, List, Dict, Any, Callable, Type
from dataclasses import dataclass
import copy
import numpy as np
import math


class DifferentialPrivacy:
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        noise_multiplier: float = 1.1,
        max_grad_norm: float = 1.0,
        device: str = "cpu"
    ):
        self.epsilon = epsilon
        self.delta = delta
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.device = device
        
        self.privacy_engine = None
        self.optimizer = None
        self.model = None
        self.sampled_batch_size = None
        self.sample_rate = None
    
    def make_private(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        sample_rate: float,
        max_grad_norm: Optional[float] = None,
        noise_multiplier: Optional[float] = None
    ) -> Tuple[nn.Module, Optimizer]:
        self.model = model
        self.optimizer = optimizer
        self.sample_rate = sample_rate
        
        if max_grad_norm is not None:
            self.max_grad_norm = max_grad_norm
        if noise_multiplier is not None:
            self.noise_multiplier = noise_multiplier
        
        self.privacy_engine = PrivacyEngine(
            model,
            noise_multiplier=self.noise_multiplier,
            max_grad_norm=self.max_grad_norm,
            device=self.device
        )
        
        private_optimizer = PrivateOptimizer(
            optimizer,
            self.privacy_engine,
            sample_rate=self.sample_rate
        )
        
        return model, private_optimizer
    
    def get_privacy_spent(
        self,
        steps: int,
        sample_rate: Optional[float] = None
    ) -> Tuple[float, float]:
        if sample_rate is None:
            sample_rate = self.sample_rate
        
        if sample_rate is None:
            raise ValueError("Sample rate must be provided.")
        
        orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
        
        rdp = self._compute_rdp(
            sample_rate=sample_rate,
            noise_multiplier=self.noise_multiplier,
            steps=steps,
            orders=orders
        )
        
        eps, best_alpha = self._get_privacy_spent(orders, rdp, self.delta)
        
        return eps, best_alpha
    
    def _compute_rdp(
        self,
        sample_rate: float,
        noise_multiplier: float,
        steps: int,
        orders: List[float]
    ) -> List[float]:
        rdp = []
        for q in orders:
            rdp.append(
                steps * self._compute_rdp_single(
                    sample_rate, noise_multiplier, q
                )
            )
        return rdp
    
    def _compute_rdp_single(
        self,
        sample_rate: float,
        noise_multiplier: float,
        alpha: float
    ) -> float:
        if noise_multiplier == 0:
            return float('inf')
        
        if alpha == float('inf'):
            return 0
        
        def _log_add(x, y):
            if x == float('inf') or y == float('inf'):
                return float('inf')
            max_val = max(x, y)
            return max_val + math.log(1 + math.exp(-abs(x - y)))
        
        def _log_sub(x, y):
            if x == float('inf') or y == float('inf'):
                return float('inf')
            max_val = max(x, y)
            return max_val + math.log(1 - math.exp(-abs(x - y)))
        
        term1 = (alpha - 1) / (2 * noise_multiplier ** 2)
        term2 = (alpha - 1) * math.log(1 - sample_rate)
        
        if term2 == float('inf'):
            return float('inf')
        
        log_a = term1 + term2
        log_b = math.log(sample_rate * (2 * alpha - 1) / (2 * noise_multiplier ** 2))
        
        log_max = max(log_a, log_b)
        exp_a = math.exp(log_a - log_max)
        exp_b = math.exp(log_b - log_max)
        
        result = log_max + math.log(exp_a + exp_b)
        
        return result
    
    def _get_privacy_spent(
        self,
        orders: List[float],
        rdp: List[float],
        delta: float
    ) -> Tuple[float, float]:
        if delta == 0:
            return float('inf'), None
        
        if len(orders) != len(rdp):
            raise ValueError("Length of orders and rdp must be the same.")
        
        eps = float('inf')
        best_alpha = None
        
        for i in range(len(orders)):
            alpha = orders[i]
            rdp_at_alpha = rdp[i]
            
            if delta == 1:
                current_eps = rdp_at_alpha
            else:
                current_eps = rdp_at_alpha - (math.log(delta) + math.log(alpha) + math.log(alpha - 1)) / (alpha - 1)
            
            if current_eps < eps:
                eps = current_eps
                best_alpha = alpha
        
        return eps, best_alpha


class PrivacyEngine:
    def __init__(
        self,
        model: nn.Module,
        noise_multiplier: float = 1.1,
        max_grad_norm: float = 1.0,
        device: str = "cpu"
    ):
        self.model = model
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.device = device
        
        self._hook_handles = []
        self._clipped_grads = {}
        self._accumulated_squared_norms = {}
        self._num_gradient_accumulations = 0
    
    def attach(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self._clipped_grads[name] = None
                self._accumulated_squared_norms[name] = 0.0
    
    def clip_and_accumulate(self):
        total_norm = 0.0
        
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        
        total_norm = total_norm ** 0.5
        
        clip_coef = min(self.max_grad_norm / (total_norm + 1e-6), 1.0)
        
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                clipped_grad = param.grad.data * clip_coef
                
                if self._clipped_grads[name] is None:
                    self._clipped_grads[name] = torch.zeros_like(clipped_grad)
                
                self._clipped_grads[name].add_(clipped_grad)
                
                squared_norm = clipped_grad.pow(2).sum()
                self._accumulated_squared_norms[name] += squared_norm.item()
        
        self._num_gradient_accumulations += 1
    
    def add_noise_and_scale(self, batch_size: int):
        if self._num_gradient_accumulations == 0:
            return
        
        noise_scale = self.noise_multiplier * self.max_grad_norm
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                clipped_grad = self._clipped_grads[name]
                
                noise = torch.randn_like(clipped_grad) * noise_scale
                
                final_grad = (clipped_grad + noise) / self._num_gradient_accumulations
                
                param.grad = final_grad
        
        self._clear_accumulated_grads()
    
    def _clear_accumulated_grads(self):
        for name in self._clipped_grads:
            self._clipped_grads[name] = None
            self._accumulated_squared_norms[name] = 0.0
        self._num_gradient_accumulations = 0


class PrivateOptimizer(Optimizer):
    def __init__(
        self,
        optimizer: Optimizer,
        privacy_engine: PrivacyEngine,
        sample_rate: float
    ):
        self.optimizer = optimizer
        self.privacy_engine = privacy_engine
        self.sample_rate = sample_rate
        self.defaults = optimizer.defaults
        self.param_groups = optimizer.param_groups
        self.state = optimizer.state
    
    def zero_grad(self, set_to_none: bool = False):
        self.optimizer.zero_grad(set_to_none=set_to_none)
    
    def step(self, closure: Optional[Callable] = None):
        if self.privacy_engine._num_gradient_accumulations > 0:
            batch_size = int(1 / self.sample_rate) if self.sample_rate > 0 else 1
            self.privacy_engine.add_noise_and_scale(batch_size)
        
        loss = None
        if closure is not None:
            loss = closure()
        
        self.optimizer.step()
        
        return loss


class FederatedLearning:
    def __init__(
        self,
        num_clients: int = 10,
        clients_per_round: int = 5,
        local_epochs: int = 5,
        learning_rate: float = 0.01,
        device: str = "cpu"
    ):
        self.num_clients = num_clients
        self.clients_per_round = clients_per_round
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.device = device
        
        self.global_model = None
        self.client_models = {}
        self.client_optimizers = {}
        self.client_data = {}
    
    def initialize(self, global_model: nn.Module):
        self.global_model = copy.deepcopy(global_model)
        
        for client_id in range(self.num_clients):
            self.client_models[client_id] = copy.deepcopy(global_model)
            self.client_optimizers[client_id] = torch.optim.SGD(
                self.client_models[client_id].parameters(),
                lr=self.learning_rate
            )
    
    def set_client_data(self, client_id: int, data):
        self.client_data[client_id] = data
    
    def sample_clients(self) -> List[int]:
        num_samples = min(self.clients_per_round, self.num_clients)
        return np.random.choice(self.num_clients, num_samples, replace=False).tolist()
    
    def train_round(
        self,
        client_ids: List[int],
        criterion: nn.Module = None
    ) -> Dict[str, Any]:
        if self.global_model is None:
            raise ValueError("Global model not initialized.")
        
        client_weights = {}
        client_losses = {}
        
        for client_id in client_ids:
            self._sync_client_model(client_id)
            
            if client_id in self.client_data:
                local_loss = self._train_client_locally(
                    client_id,
                    self.client_data[client_id],
                    criterion
                )
                client_losses[client_id] = local_loss
                client_weights[client_id] = self._get_client_weights(client_id)
        
        self._aggregate_updates(client_weights)
        
        return {
            'participating_clients': client_ids,
            'client_losses': client_losses,
            'avg_loss': np.mean(list(client_losses.values())) if client_losses else 0.0
        }
    
    def _sync_client_model(self, client_id: int):
        if client_id not in self.client_models:
            self.client_models[client_id] = copy.deepcopy(self.global_model)
            self.client_optimizers[client_id] = torch.optim.SGD(
                self.client_models[client_id].parameters(),
                lr=self.learning_rate
            )
        
        global_state_dict = self.global_model.state_dict()
        self.client_models[client_id].load_state_dict(global_state_dict)
    
    def _train_client_locally(
        self,
        client_id: int,
        data_loader,
        criterion: nn.Module = None
    ) -> float:
        model = self.client_models[client_id]
        optimizer = self.client_optimizers[client_id]
        
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_batches = 0
            
            for batch in data_loader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    inputs, targets = batch[0], batch[1]
                else:
                    inputs = batch
                    targets = None
                
                inputs = inputs.to(self.device)
                if targets is not None:
                    targets = targets.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = model(inputs)
                
                if criterion is not None and targets is not None:
                    loss = criterion(outputs, targets)
                else:
                    loss = F.mse_loss(outputs, inputs)
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                epoch_batches += 1
            
            if epoch_batches > 0:
                total_loss += epoch_loss / epoch_batches
        
        return total_loss / self.local_epochs if self.local_epochs > 0 else 0.0
    
    def _get_client_weights(self, client_id: int) -> Dict[str, torch.Tensor]:
        return {
            name: param.data.clone()
            for name, param in self.client_models[client_id].named_parameters()
        }
    
    def _aggregate_updates(self, client_weights: Dict[int, Dict[str, torch.Tensor]]):
        if not client_weights:
            return
        
        num_clients = len(client_weights)
        global_state_dict = self.global_model.state_dict()
        
        for name in global_state_dict:
            if global_state_dict[name].dtype in [torch.float32, torch.float64]:
                aggregated = torch.zeros_like(global_state_dict[name])
                
                for client_id in client_weights:
                    if name in client_weights[client_id]:
                        aggregated += client_weights[client_id][name]
                
                global_state_dict[name] = aggregated / num_clients
        
        self.global_model.load_state_dict(global_state_dict)
    
    def get_global_model(self) -> nn.Module:
        return self.global_model


class SecureAggregation:
    def __init__(
        self,
        encryption_method: str = "paillier",
        key_size: int = 2048,
        device: str = "cpu"
    ):
        self.encryption_method = encryption_method
        self.key_size = key_size
        self.device = device
        
        self.public_key = None
        self.private_key = None
    
    def generate_keys(self):
        if self.encryption_method == "paillier":
            self.public_key, self.private_key = self._generate_paillier_keys()
        else:
            self.public_key = None
            self.private_key = None
    
    def _generate_paillier_keys(self) -> Tuple[Any, Any]:
        p = self._generate_prime(self.key_size // 2)
        q = self._generate_prime(self.key_size // 2)
        
        n = p * q
        g = n + 1
        
        lcm = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
        
        public_key = {'n': n, 'g': g}
        private_key = {'lambda': lcm, 'mu': self._mod_inverse(lcm, n)}
        
        return public_key, private_key
    
    def _generate_prime(self, bits: int) -> int:
        while True:
            candidate = np.random.randint(2 ** (bits - 1), 2 ** bits)
            if self._is_prime(candidate):
                return candidate
    
    def _is_prime(self, n: int, k: int = 5) -> bool:
        if n < 2:
            return False
        if n == 2 or n == 3:
            return True
        if n % 2 == 0:
            return False
        
        r = 0
        d = n - 1
        while d % 2 == 0:
            r += 1
            d //= 2
        
        for _ in range(k):
            a = np.random.randint(2, n - 1)
            x = pow(a, d, n)
            
            if x == 1 or x == n - 1:
                continue
            
            for __ in range(r - 1):
                x = pow(x, 2, n)
                if x == n - 1:
                    break
            else:
                return False
        
        return True
    
    def _mod_inverse(self, a: int, m: int) -> int:
        g, x, _ = self._extended_gcd(a, m)
        if g != 1:
            raise Exception('Modular inverse does not exist')
        return x % m
    
    def _extended_gcd(self, a: int, b: int) -> Tuple[int, int, int]:
        if a == 0:
            return b, 0, 1
        g, x, y = self._extended_gcd(b % a, a)
        return g, y - (b // a) * x, x
    
    def encrypt_tensor(self, tensor: torch.Tensor) -> np.ndarray:
        if self.public_key is None or self.encryption_method != "paillier":
            return tensor.cpu().numpy()
        
        n = self.public_key['n']
        g = self.public_key['g']
        
        values = tensor.cpu().numpy()
        
        r = np.random.randint(1, n, size=values.shape)
        
        n_squared = n * n
        encrypted = (
            np.power(g, values.astype(np.int64), n_squared) *
            np.power(r, n, n_squared)
        ) % n_squared
        
        return encrypted
    
    def decrypt_tensor(self, encrypted: np.ndarray) -> np.ndarray:
        if self.private_key is None or self.encryption_method != "paillier":
            return encrypted
        
        n = self.public_key['n']
        n_squared = n * n
        lambda_val = self.private_key['lambda']
        mu = self.private_key['mu']
        
        def l_function(x):
            return (x - 1) // n
        
        decrypted = (
            l_function(np.power(encrypted.astype(np.int64), lambda_val, n_squared)) *
            mu
        ) % n
        
        return decrypted
    
    def aggregate_encrypted(
        self,
        encrypted_tensors: List[np.ndarray]
    ) -> np.ndarray:
        if self.public_key is None or self.encryption_method != "paillier":
            return np.sum(encrypted_tensors, axis=0)
        
        n_squared = self.public_key['n'] * self.public_key['n']
        
        aggregated = np.ones_like(encrypted_tensors[0], dtype=np.int64)
        for enc in encrypted_tensors:
            aggregated = (aggregated * enc.astype(np.int64)) % n_squared
        
        return aggregated


class PrivacyEngineWrapper:
    def __init__(
        self,
        use_differential_privacy: bool = True,
        use_federated_learning: bool = False,
        use_secure_aggregation: bool = False,
        dp_epsilon: float = 1.0,
        dp_delta: float = 1e-5,
        dp_noise_multiplier: float = 1.1,
        fl_num_clients: int = 10,
        fl_clients_per_round: int = 5,
        fl_local_epochs: int = 5,
        sa_encryption_method: str = "paillier",
        device: str = "cpu"
    ):
        self.use_differential_privacy = use_differential_privacy
        self.use_federated_learning = use_federated_learning
        self.use_secure_aggregation = use_secure_aggregation
        self.device = device
        
        self.differential_privacy = None
        self.federated_learning = None
        self.secure_aggregation = None
        
        if use_differential_privacy:
            self.differential_privacy = DifferentialPrivacy(
                epsilon=dp_epsilon,
                delta=dp_delta,
                noise_multiplier=dp_noise_multiplier,
                device=device
            )
        
        if use_federated_learning:
            self.federated_learning = FederatedLearning(
                num_clients=fl_num_clients,
                clients_per_round=fl_clients_per_round,
                local_epochs=fl_local_epochs,
                device=device
            )
        
        if use_secure_aggregation:
            self.secure_aggregation = SecureAggregation(
                encryption_method=sa_encryption_method,
                device=device
            )
        
        if self.secure_aggregation:
            self.secure_aggregation.generate_keys()
    
    def make_private_optimizer(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        sample_rate: float
    ) -> Tuple[nn.Module, Optimizer]:
        if not self.use_differential_privacy:
            return model, optimizer
        
        return self.differential_privacy.make_private(
            model, optimizer, sample_rate
        )
    
    def get_privacy_spent(self, steps: int, sample_rate: float) -> Tuple[float, float]:
        if not self.use_differential_privacy:
            return float('inf'), 0.0
        
        return self.differential_privacy.get_privacy_spent(steps, sample_rate)
    
    def initialize_federated(self, global_model: nn.Module):
        if self.federated_learning:
            self.federated_learning.initialize(global_model)
    
    def train_federated_round(
        self,
        criterion: nn.Module = None
    ) -> Dict[str, Any]:
        if not self.federated_learning:
            return {'error': 'Federated learning not enabled'}
        
        client_ids = self.federated_learning.sample_clients()
        return self.federated_learning.train_round(client_ids, criterion)
    
    def get_global_model(self) -> Optional[nn.Module]:
        if self.federated_learning:
            return self.federated_learning.get_global_model()
        return None
    
    def secure_aggregate(
        self,
        tensors: List[torch.Tensor]
    ) -> torch.Tensor:
        if not self.use_secure_aggregation or self.secure_aggregation is None:
            return torch.stack(tensors).mean(dim=0)
        
        encrypted = [
            self.secure_aggregation.encrypt_tensor(t)
            for t in tensors
        ]
        
        aggregated_encrypted = self.secure_aggregation.aggregate_encrypted(encrypted)
        
        decrypted = self.secure_aggregation.decrypt_tensor(aggregated_encrypted)
        
        return torch.tensor(decrypted, dtype=torch.float32, device=self.device) / len(tensors)
