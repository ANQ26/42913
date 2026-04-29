import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any, Type, Union
from dataclasses import dataclass
import copy
import numpy as np
import hashlib
import struct


@dataclass
class FeatureEncryptionConfig:
    encryption_type: str = "secure_hash"
    hash_algorithm: str = "sha256"
    salt_length: int = 16
    feature_chunk_size: int = 64
    use_secure_aggregation: bool = False
    use_local_encryption: bool = True
    privacy_noise_scale: float = 0.01


class FeatureEncryptor:
    def __init__(
        self,
        config: Optional[FeatureEncryptionConfig] = None,
        device: str = "cpu"
    ):
        self.config = config or FeatureEncryptionConfig()
        self.device = device
        
        self._salt_cache = {}
        self._encryption_keys = {}
    
    def generate_salt(self, length: int = None) -> bytes:
        if length is None:
            length = self.config.salt_length
        return np.random.bytes(length)
    
    def secure_hash(
        self,
        features: torch.Tensor,
        salt: Optional[bytes] = None
    ) -> torch.Tensor:
        if salt is None:
            salt = self.generate_salt()
        
        features_np = features.cpu().numpy()
        
        hashed_features = np.zeros_like(features_np)
        
        for i in range(features_np.shape[0]):
            if features_np.ndim > 1:
                feature_bytes = features_np[i].tobytes()
            else:
                feature_bytes = features_np.tobytes()
            
            hash_obj = hashlib.new(self.config.hash_algorithm)
            hash_obj.update(salt)
            hash_obj.update(feature_bytes)
            
            hash_digest = hash_obj.digest()
            
            hash_values = np.frombuffer(hash_digest, dtype=np.uint8)
            
            if features_np.ndim > 1:
                num_features = features_np.shape[1]
                hashed_features[i] = self._hash_to_features(hash_values, num_features)
            else:
                num_features = features_np.shape[0]
                hashed_features = self._hash_to_features(hash_values, num_features)
        
        return torch.tensor(hashed_features, dtype=features.dtype, device=features.device)
    
    def _hash_to_features(
        self,
        hash_values: np.ndarray,
        num_features: int
    ) -> np.ndarray:
        features = np.zeros(num_features, dtype=np.float32)
        
        for i in range(num_features):
            hash_idx = i % len(hash_values)
            byte_val = hash_values[hash_idx]
            
            normalized = (byte_val / 255.0) * 2.0 - 1.0
            features[i] = normalized
        
        return features
    
    def add_privacy_noise(
        self,
        features: torch.Tensor,
        noise_scale: Optional[float] = None,
        clip_max: float = 1.0
    ) -> torch.Tensor:
        if noise_scale is None:
            noise_scale = self.config.privacy_noise_scale
        
        clipped_features = torch.clamp(features, -clip_max, clip_max)
        
        noise = torch.randn_like(clipped_features) * noise_scale
        
        noisy_features = clipped_features + noise
        
        return noisy_features
    
    def secure_aggregate(
        self,
        feature_list: List[torch.Tensor],
        use_encryption: bool = True
    ) -> torch.Tensor:
        if not feature_list:
            return torch.tensor([])
        
        if use_encryption and self.config.use_secure_aggregation:
            encrypted_list = []
            salt = self.generate_salt()
            
            for features in feature_list:
                encrypted = self.secure_hash(features, salt)
                encrypted_list.append(encrypted)
            
            stacked = torch.stack(encrypted_list)
            aggregated = torch.mean(stacked, dim=0)
            
            return aggregated
        else:
            stacked = torch.stack(feature_list)
            aggregated = torch.mean(stacked, dim=0)
            
            return aggregated
    
    def blind_index(
        self,
        features: torch.Tensor,
        num_bins: int = 100
    ) -> torch.Tensor:
        min_val = features.min(dim=-1, keepdim=True)[0]
        max_val = features.max(dim=-1, keepdim=True)[0]
        
        normalized = (features - min_val) / (max_val - min_val + 1e-10)
        
        binned = (normalized * (num_bins - 1)).long()
        
        return binned
    
    def feature_masking(
        self,
        features: torch.Tensor,
        mask_ratio: float = 0.3,
        use_random_mask: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if use_random_mask:
            mask = torch.rand_like(features) > mask_ratio
        else:
            feature_dim = features.shape[-1]
            num_mask = int(feature_dim * mask_ratio)
            mask_indices = np.random.choice(feature_dim, num_mask, replace=False)
            mask = torch.ones_like(features, dtype=torch.bool)
            mask[..., mask_indices] = False
        
        masked_features = features * mask.float()
        
        return masked_features, mask
    
    def differential_privacy_encrypt(
        self,
        features: torch.Tensor,
        epsilon: float = 1.0,
        sensitivity: float = 1.0
    ) -> torch.Tensor:
        noise_scale = sensitivity / epsilon
        
        laplace_noise = torch.tensor(
            np.random.laplace(0, noise_scale, features.shape),
            dtype=features.dtype,
            device=features.device
        )
        
        dp_features = features + laplace_noise
        
        return dp_features


class LocalInferenceCache:
    def __init__(
        self,
        max_size: int = 1000,
        eviction_policy: str = "lru",
        device: str = "cpu"
    ):
        self.max_size = max_size
        self.eviction_policy = eviction_policy
        self.device = device
        
        self._cache = {}
        self._access_counts = {}
        self._access_times = {}
        self._time_counter = 0
    
    def get(
        self,
        key: Union[str, int, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if isinstance(key, torch.Tensor):
            key = self._tensor_to_key(key)
        
        if key in self._cache:
            self._access_counts[key] = self._access_counts.get(key, 0) + 1
            self._access_times[key] = self._time_counter
            self._time_counter += 1
            return self._cache[key]
        
        return None
    
    def set(
        self,
        key: Union[str, int, torch.Tensor],
        value: torch.Tensor
    ):
        if isinstance(key, torch.Tensor):
            key = self._tensor_to_key(key)
        
        if len(self._cache) >= self.max_size and key not in self._cache:
            self._evict()
        
        self._cache[key] = value.to(self.device)
        self._access_counts[key] = 1
        self._access_times[key] = self._time_counter
        self._time_counter += 1
    
    def _tensor_to_key(self, tensor: torch.Tensor) -> str:
        tensor_hash = hashlib.sha256(tensor.cpu().numpy().tobytes()).hexdigest()
        return f"tensor_{tensor_hash}"
    
    def _evict(self):
        if not self._cache:
            return
        
        if self.eviction_policy == "lru":
            oldest_key = min(self._access_times.keys(), key=lambda k: self._access_times[k])
        elif self.eviction_policy == "lfu":
            least_count_key = min(self._access_counts.keys(), key=lambda k: self._access_counts[k])
            oldest_key = least_count_key
        else:
            oldest_key = next(iter(self._cache.keys()))
        
        del self._cache[oldest_key]
        del self._access_counts[oldest_key]
        del self._access_times[oldest_key]
    
    def clear(self):
        self._cache.clear()
        self._access_counts.clear()
        self._access_times.clear()
        self._time_counter = 0
    
    def __len__(self) -> int:
        return len(self._cache)


class EdgeOptimizedModel(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        quantization_type: str = "dynamic",
        pruning_amount: float = 0.5,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.base_model = base_model
        self.quantization_type = quantization_type
        self.pruning_amount = pruning_amount
        self.device = device
        
        self._is_optimized = False
        self._optimized_model = None
        self._input_cache = LocalInferenceCache(max_size=500, device=device)
        self._output_cache = LocalInferenceCache(max_size=500, device=device)
        
        self.use_caching = True
        self.cache_hit_threshold = 0.7
    
    def optimize(
        self,
        calibration_data: Optional[torch.Tensor] = None,
        use_quantization: bool = True,
        use_pruning: bool = True
    ):
        optimized_model = copy.deepcopy(self.base_model)
        
        if use_pruning and self.pruning_amount > 0:
            import torch.nn.utils.prune as prune
            
            for name, module in optimized_model.named_modules():
                if isinstance(module, nn.Linear):
                    prune.l1_unstructured(module, name='weight', amount=self.pruning_amount)
            
            for name, module in optimized_model.named_modules():
                if isinstance(module, nn.Linear):
                    try:
                        prune.remove(module, 'weight')
                    except ValueError:
                        pass
        
        if use_quantization:
            try:
                if self.quantization_type == "static" and calibration_data is not None:
                    torch.backends.quantized.engine = 'fbgemm'
                    
                    optimized_model.eval()
                    optimized_model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
                    model_prepared = torch.quantization.prepare(optimized_model)
                    
                    with torch.no_grad():
                        if calibration_data.dim() == 2:
                            for sample in calibration_data:
                                model_prepared(sample.unsqueeze(0))
                        else:
                            model_prepared(calibration_data)
                    
                    self._optimized_model = torch.quantization.convert(model_prepared)
                else:
                    self._optimized_model = torch.quantization.quantize_dynamic(
                        optimized_model,
                        {nn.Linear, nn.LSTM, nn.GRU},
                        dtype=torch.qint8
                    )
            except Exception as e:
                print(f"Quantization failed: {e}, using original model")
                self._optimized_model = optimized_model
        else:
            self._optimized_model = optimized_model
        
        self._optimized_model.to(self.device)
        self._is_optimized = True
        
        return self._optimized_model
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._is_optimized:
            self.optimize()
        
        if self.use_caching:
            cached_output = self._output_cache.get(x)
            if cached_output is not None:
                return cached_output
        
        x = x.to(self.device)
        
        with torch.no_grad():
            output = self._optimized_model(x)
        
        if self.use_caching:
            self._output_cache.set(x, output)
        
        return output
    
    def get_optimization_stats(self) -> Dict[str, Any]:
        stats = {
            'is_optimized': self._is_optimized,
            'quantization_type': self.quantization_type,
            'pruning_amount': self.pruning_amount,
            'device': self.device,
            'cache_size': len(self._output_cache),
            'use_caching': self.use_caching
        }
        
        if self._is_optimized and self._optimized_model is not None:
            stats['optimized_model_size'] = self._get_model_size(self._optimized_model)
            stats['original_model_size'] = self._get_model_size(self.base_model)
            stats['size_reduction'] = (
                1 - stats['optimized_model_size'] / stats['original_model_size']
            )
        
        return stats
    
    def _get_model_size(self, model: nn.Module) -> int:
        size = 0
        for param in model.parameters():
            size += param.nelement() * param.element_size()
        for buffer in model.buffers():
            size += buffer.nelement() * buffer.element_size()
        return size


class EdgeInferenceEngine:
    def __init__(
        self,
        device: str = "cpu",
        use_quantization: bool = True,
        use_pruning: bool = True,
        use_caching: bool = True,
        use_feature_encryption: bool = True,
        encryption_config: Optional[FeatureEncryptionConfig] = None
    ):
        self.device = device
        self.use_quantization = use_quantization
        self.use_pruning = use_pruning
        self.use_caching = use_caching
        self.use_feature_encryption = use_feature_encryption
        
        self._models: Dict[str, EdgeOptimizedModel] = {}
        self._model_configs: Dict[str, Dict] = {}
        
        if use_feature_encryption:
            self.feature_encryptor = FeatureEncryptor(
                config=encryption_config,
                device=device
            )
        else:
            self.feature_encryptor = None
        
        self._global_cache = LocalInferenceCache(max_size=1000, device=device)
        
        self._inference_stats = {
            'total_inferences': 0,
            'cache_hits': 0,
            'total_latency_ms': 0.0
        }
    
    def register_model(
        self,
        name: str,
        model: nn.Module,
        quantization_type: str = "dynamic",
        pruning_amount: float = 0.5,
        optimize_now: bool = True,
        calibration_data: Optional[torch.Tensor] = None
    ):
        edge_model = EdgeOptimizedModel(
            base_model=model,
            quantization_type=quantization_type,
            pruning_amount=pruning_amount,
            device=self.device
        )
        edge_model.use_caching = self.use_caching
        
        self._models[name] = edge_model
        self._model_configs[name] = {
            'quantization_type': quantization_type,
            'pruning_amount': pruning_amount
        }
        
        if optimize_now:
            edge_model.optimize(
                calibration_data=calibration_data,
                use_quantization=self.use_quantization,
                use_pruning=self.use_pruning
            )
        
        return edge_model
    
    def infer(
        self,
        model_name: str,
        inputs: torch.Tensor,
        use_encryption: bool = False,
        use_caching: bool = None
    ) -> torch.Tensor:
        import time
        
        start_time = time.time()
        
        if model_name not in self._models:
            raise ValueError(f"Model '{model_name}' not registered.")
        
        model = self._models[model_name]
        
        if use_caching is None:
            use_caching = self.use_caching
        
        if use_encryption and self.feature_encryptor is not None:
            inputs = self.feature_encryptor.add_privacy_noise(inputs)
        
        if use_caching:
            cached_output = model._output_cache.get(inputs)
            if cached_output is not None:
                self._inference_stats['cache_hits'] += 1
                self._inference_stats['total_inferences'] += 1
                self._inference_stats['total_latency_ms'] += (time.time() - start_time) * 1000
                return cached_output
        
        outputs = model(inputs)
        
        self._inference_stats['total_inferences'] += 1
        self._inference_stats['total_latency_ms'] += (time.time() - start_time) * 1000
        
        return outputs
    
    def batch_infer(
        self,
        model_name: str,
        inputs_list: List[torch.Tensor],
        batch_size: int = 32
    ) -> List[torch.Tensor]:
        if model_name not in self._models:
            raise ValueError(f"Model '{model_name}' not registered.")
        
        model = self._models[model_name]
        
        all_outputs = []
        
        for i in range(0, len(inputs_list), batch_size):
            batch_inputs = torch.stack(inputs_list[i:i + batch_size])
            batch_outputs = model(batch_inputs)
            all_outputs.extend([batch_outputs[j] for j in range(batch_outputs.shape[0])])
        
        return all_outputs
    
    def encrypt_features(
        self,
        features: torch.Tensor,
        encryption_type: str = "noise"
    ) -> torch.Tensor:
        if self.feature_encryptor is None:
            return features
        
        if encryption_type == "noise":
            return self.feature_encryptor.add_privacy_noise(features)
        elif encryption_type == "hash":
            return self.feature_encryptor.secure_hash(features)
        elif encryption_type == "dp":
            return self.feature_encryptor.differential_privacy_encrypt(features)
        else:
            return features
    
    def secure_aggregate_features(
        self,
        feature_list: List[torch.Tensor]
    ) -> torch.Tensor:
        if self.feature_encryptor is None:
            return torch.stack(feature_list).mean(dim=0)
        
        return self.feature_encryptor.secure_aggregate(feature_list)
    
    def get_inference_stats(self) -> Dict[str, Any]:
        stats = self._inference_stats.copy()
        
        if stats['total_inferences'] > 0:
            stats['avg_latency_ms'] = stats['total_latency_ms'] / stats['total_inferences']
            stats['cache_hit_rate'] = stats['cache_hits'] / stats['total_inferences']
        else:
            stats['avg_latency_ms'] = 0.0
            stats['cache_hit_rate'] = 0.0
        
        stats['registered_models'] = list(self._models.keys())
        
        for model_name, model in self._models.items():
            stats[f'model_{model_name}_stats'] = model.get_optimization_stats()
        
        return stats
    
    def clear_caches(self):
        for model in self._models.values():
            model._input_cache.clear()
            model._output_cache.clear()
        self._global_cache.clear()
    
    def get_model(self, name: str) -> Optional[EdgeOptimizedModel]:
        return self._models.get(name)


class ModelCompressor:
    def __init__(
        self,
        device: str = "cpu"
    ):
        self.device = device
    
    def compress(
        self,
        model: nn.Module,
        compression_type: str = "quantization",
        **kwargs
    ) -> nn.Module:
        if compression_type == "quantization":
            return self._quantize(model, **kwargs)
        elif compression_type == "pruning":
            return self._prune(model, **kwargs)
        elif compression_type == "distillation":
            return self._distill(model, **kwargs)
        elif compression_type == "all":
            return self._compress_all(model, **kwargs)
        else:
            raise ValueError(f"Unknown compression type: {compression_type}")
    
    def _quantize(
        self,
        model: nn.Module,
        quantization_type: str = "dynamic",
        calibration_data: Optional[torch.Tensor] = None
    ) -> nn.Module:
        try:
            if quantization_type == "static" and calibration_data is not None:
                torch.backends.quantized.engine = 'fbgemm'
                
                model_copy = copy.deepcopy(model)
                model_copy.eval()
                model_copy.qconfig = torch.quantization.get_default_qconfig('fbgemm')
                model_prepared = torch.quantization.prepare(model_copy)
                
                with torch.no_grad():
                    if calibration_data.dim() == 2:
                        for sample in calibration_data:
                            model_prepared(sample.unsqueeze(0))
                    else:
                        model_prepared(calibration_data)
                
                quantized_model = torch.quantization.convert(model_prepared)
            else:
                quantized_model = torch.quantization.quantize_dynamic(
                    model,
                    {nn.Linear, nn.LSTM, nn.GRU, nn.Conv1d},
                    dtype=torch.qint8
                )
            
            return quantized_model
        except Exception as e:
            print(f"Quantization failed: {e}, returning original model")
            return model
    
    def _prune(
        self,
        model: nn.Module,
        pruning_amount: float = 0.5,
        pruning_type: str = "unstructured"
    ) -> nn.Module:
        import torch.nn.utils.prune as prune
        
        model_copy = copy.deepcopy(model)
        
        for name, module in model_copy.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d):
                if pruning_type == "unstructured":
                    prune.l1_unstructured(module, name='weight', amount=pruning_amount)
                elif pruning_type == "structured":
                    prune.ln_structured(module, name='weight', amount=pruning_amount, n=2, dim=0)
        
        for name, module in model_copy.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d):
                try:
                    prune.remove(module, 'weight')
                except ValueError:
                    pass
        
        return model_copy
    
    def _distill(
        self,
        teacher_model: nn.Module,
        student_model: Optional[nn.Module] = None,
        train_loader=None,
        epochs: int = 5,
        temperature: float = 3.0,
        learning_rate: float = 1e-4
    ) -> nn.Module:
        if student_model is None:
            student_model = copy.deepcopy(teacher_model)
        
        teacher_model.eval()
        student_model.train()
        
        optimizer = torch.optim.Adam(student_model.parameters(), lr=learning_rate)
        
        if train_loader is not None:
            for epoch in range(epochs):
                for batch in train_loader:
                    if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                        inputs = batch[0]
                    else:
                        inputs = batch
                    
                    inputs = inputs.to(self.device)
                    
                    optimizer.zero_grad()
                    
                    with torch.no_grad():
                        teacher_outputs = teacher_model(inputs)
                    
                    student_outputs = student_model(inputs)
                    
                    soft_student = F.log_softmax(student_outputs / temperature, dim=-1)
                    soft_teacher = F.softmax(teacher_outputs / temperature, dim=-1)
                    
                    distillation_loss = F.kl_div(
                        soft_student, soft_teacher,
                        reduction='batchmean'
                    ) * (temperature ** 2)
                    
                    distillation_loss.backward()
                    optimizer.step()
        
        return student_model
    
    def _compress_all(
        self,
        model: nn.Module,
        pruning_amount: float = 0.5,
        quantization_type: str = "dynamic",
        calibration_data: Optional[torch.Tensor] = None
    ) -> nn.Module:
        pruned_model = self._prune(model, pruning_amount=pruning_amount)
        
        quantized_model = self._quantize(
            pruned_model,
            quantization_type=quantization_type,
            calibration_data=calibration_data
        )
        
        return quantized_model
    
    def get_compression_stats(
        self,
        original_model: nn.Module,
        compressed_model: nn.Module
    ) -> Dict[str, Any]:
        def _get_model_size(model: nn.Module) -> int:
            size = 0
            for param in model.parameters():
                size += param.nelement() * param.element_size()
            for buffer in model.buffers():
                size += buffer.nelement() * buffer.element_size()
            return size
        
        original_size = _get_model_size(original_model)
        compressed_size = _get_model_size(compressed_model)
        
        return {
            'original_size_bytes': original_size,
            'compressed_size_bytes': compressed_size,
            'size_reduction_ratio': 1.0 - (compressed_size / original_size),
            'compression_ratio': original_size / compressed_size if compressed_size > 0 else float('inf')
        }
