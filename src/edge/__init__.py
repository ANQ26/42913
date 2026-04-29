import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any, Type
from dataclasses import dataclass
import copy
import numpy as np

from .enhanced import (
    FeatureEncryptionConfig,
    FeatureEncryptor,
    LocalInferenceCache,
    EdgeOptimizedModel,
    EdgeInferenceEngine,
    ModelCompressor
)


class ModelQuantization:
    def __init__(
        self,
        quantization_type: str = "dynamic",
        dtype: str = "qint8"
    ):
        self.quantization_type = quantization_type
        self.dtype = self._get_dtype(dtype)
        self.quantized_model = None
        self.original_model = None
    
    def _get_dtype(self, dtype_str: str) -> torch.dtype:
        dtype_map = {
            "qint8": torch.qint8,
            "quint8": torch.quint8,
            "qint32": torch.qint32
        }
        return dtype_map.get(dtype_str, torch.qint8)
    
    def dynamic_quantize(
        self,
        model: nn.Module,
        quantize_layers: Optional[List[Type[nn.Module]]] = None
    ) -> nn.Module:
        self.original_model = copy.deepcopy(model)
        
        if quantize_layers is None:
            quantize_layers = [nn.Linear, nn.LSTM, nn.GRU]
        
        self.quantized_model = torch.quantization.quantize_dynamic(
            model,
            quantize_layers,
            dtype=self.dtype
        )
        
        return self.quantized_model
    
    def static_quantize(
        self,
        model: nn.Module,
        calibration_data: torch.Tensor,
        backend: str = "fbgemm"
    ) -> nn.Module:
        self.original_model = copy.deepcopy(model)
        
        torch.backends.quantized.engine = backend
        
        model_fp32 = copy.deepcopy(model)
        model_fp32.eval()
        
        model_fp32.qconfig = torch.quantization.get_default_qconfig(backend)
        model_prepared = torch.quantization.prepare(model_fp32)
        
        with torch.no_grad():
            if calibration_data.dim() == 2:
                for sample in calibration_data:
                    model_prepared(sample.unsqueeze(0))
            else:
                model_prepared(calibration_data)
        
        self.quantized_model = torch.quantization.convert(model_prepared)
        
        return self.quantized_model
    
    def quantize_aware_training(
        self,
        model: nn.Module,
        train_loader,
        epochs: int = 1,
        learning_rate: float = 1e-4,
        device: str = "cpu"
    ) -> nn.Module:
        self.original_model = copy.deepcopy(model)
        
        model.train()
        model.qconfig = torch.quantization.get_default_qat_qconfig('fbgemm')
        model_prepared = torch.quantization.prepare_qat(model)
        
        optimizer = torch.optim.Adam(model_prepared.parameters(), lr=learning_rate)
        
        for epoch in range(epochs):
            for batch in train_loader:
                if isinstance(batch, (list, tuple)):
                    inputs, targets = batch
                else:
                    inputs = batch
                    targets = inputs
                
                inputs = inputs.to(device)
                if targets is not None:
                    targets = targets.to(device)
                
                optimizer.zero_grad()
                
                outputs = model_prepared(inputs)
                
                if targets is not None:
                    loss = F.mse_loss(outputs, targets)
                else:
                    loss = torch.tensor(0.0, requires_grad=True)
                
                if loss.requires_grad:
                    loss.backward()
                    optimizer.step()
        
        model_prepared.eval()
        self.quantized_model = torch.quantization.convert(model_prepared)
        
        return self.quantized_model
    
    def get_quantized_model(self) -> nn.Module:
        if self.quantized_model is None:
            raise ValueError("Model has not been quantized yet.")
        return self.quantized_model
    
    def get_size_reduction(self) -> float:
        if self.original_model is None or self.quantized_model is None:
            raise ValueError("Both original and quantized models are required.")
        
        original_size = self._get_model_size(self.original_model)
        quantized_size = self._get_model_size(self.quantized_model)
        
        return 1.0 - (quantized_size / original_size)
    
    def _get_model_size(self, model: nn.Module) -> int:
        size = 0
        for param in model.parameters():
            size += param.nelement() * param.element_size()
        for buffer in model.buffers():
            size += buffer.nelement() * buffer.element_size()
        return size


class ModelPruning:
    def __init__(
        self,
        pruning_amount: float = 0.5,
        pruning_iterations: int = 3
    ):
        self.pruning_amount = pruning_amount
        self.pruning_iterations = pruning_iterations
        self.pruned_model = None
        self.original_model = None
        self.pruning_masks = {}
    
    def prune(
        self,
        model: nn.Module,
        pruning_type: str = "unstructured",
        target_layers: Optional[List[str]] = None
    ) -> nn.Module:
        self.original_model = copy.deepcopy(model)
        
        pruned_model = copy.deepcopy(model)
        
        for iteration in range(self.pruning_iterations):
            amount = self.pruning_amount ** (iteration + 1)
            
            for name, module in pruned_model.named_modules():
                if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d):
                    if target_layers is None or any(tl in name for tl in target_layers):
                        if pruning_type == "unstructured":
                            import torch.nn.utils.prune as prune
                            prune.l1_unstructured(module, name='weight', amount=amount)
                        elif pruning_type == "structured":
                            import torch.nn.utils.prune as prune
                            prune.ln_structured(module, name='weight', amount=amount, n=2, dim=0)
            
            self._store_pruning_masks(pruned_model)
        
        self.pruned_model = pruned_model
        return pruned_model
    
    def remove_pruning_reparametrization(self, model: Optional[nn.Module] = None) -> nn.Module:
        if model is None:
            model = self.pruned_model
        
        import torch.nn.utils.prune as prune
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d):
                try:
                    prune.remove(module, 'weight')
                except ValueError:
                    pass
        
        return model
    
    def _store_pruning_masks(self, model: nn.Module):
        import torch.nn.utils.prune as prune
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv1d):
                if hasattr(module, 'weight_mask'):
                    self.pruning_masks[name] = module.weight_mask.detach().clone()
    
    def get_sparsity(self, model: Optional[nn.Module] = None) -> float:
        if model is None:
            model = self.pruned_model
        
        if model is None:
            raise ValueError("No model available to compute sparsity.")
        
        total_params = 0
        zero_params = 0
        
        for name, param in model.named_parameters():
            if 'weight' in name:
                total_params += param.nelement()
                zero_params += torch.sum(param == 0).item()
        
        return zero_params / total_params if total_params > 0 else 0.0


class KnowledgeDistillation:
    def __init__(
        self,
        temperature: float = 3.0,
        distillation_weight: float = 0.5,
        device: str = "cpu"
    ):
        self.temperature = temperature
        self.distillation_weight = distillation_weight
        self.device = device
        self.teacher_model = None
        self.student_model = None
    
    def set_teacher_model(self, model: nn.Module):
        self.teacher_model = copy.deepcopy(model)
        self.teacher_model.eval()
        self.teacher_model.to(self.device)
    
    def set_student_model(self, model: nn.Module):
        self.student_model = model
        self.student_model.to(self.device)
    
    def distill(
        self,
        train_loader,
        epochs: int = 10,
        learning_rate: float = 1e-4,
        validation_loader=None
    ) -> nn.Module:
        if self.teacher_model is None or self.student_model is None:
            raise ValueError("Both teacher and student models must be set before distillation.")
        
        optimizer = torch.optim.Adam(self.student_model.parameters(), lr=learning_rate)
        
        for epoch in range(epochs):
            self.student_model.train()
            
            for batch in train_loader:
                if isinstance(batch, (list, tuple)):
                    inputs, targets = batch
                else:
                    inputs = batch
                    targets = None
                
                inputs = inputs.to(self.device)
                if targets is not None:
                    targets = targets.to(self.device)
                
                optimizer.zero_grad()
                
                with torch.no_grad():
                    teacher_outputs = self.teacher_model(inputs)
                
                student_outputs = self.student_model(inputs)
                
                distillation_loss = self._compute_distillation_loss(
                    student_outputs, teacher_outputs
                )
                
                if targets is not None:
                    task_loss = F.mse_loss(student_outputs, targets)
                    total_loss = (
                        self.distillation_weight * distillation_loss +
                        (1 - self.distillation_weight) * task_loss
                    )
                else:
                    total_loss = distillation_loss
                
                total_loss.backward()
                optimizer.step()
        
        return self.student_model
    
    def _compute_distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
        
        distillation_loss = F.kl_div(
            soft_student, soft_teacher,
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        return distillation_loss


class EdgeInference:
    def __init__(
        self,
        target_device: str = "cpu",
        use_quantization: bool = True,
        use_pruning: bool = True,
        use_distillation: bool = False,
        device: str = "cpu"
    ):
        self.target_device = target_device
        self.use_quantization = use_quantization
        self.use_pruning = use_pruning
        self.use_distillation = use_distillation
        self.device = device
        
        self.original_model = None
        self.optimized_model = None
        
        self.quantizer = None
        self.pruner = None
        self.distiller = None
    
    def optimize(
        self,
        model: nn.Module,
        calibration_data: Optional[torch.Tensor] = None,
        train_loader=None,
        teacher_model: Optional[nn.Module] = None,
        quantization_type: str = "dynamic",
        pruning_amount: float = 0.5,
        temperature: float = 3.0
    ) -> nn.Module:
        self.original_model = copy.deepcopy(model)
        optimized_model = copy.deepcopy(model)
        
        if self.use_distillation and teacher_model is not None and train_loader is not None:
            self.distiller = KnowledgeDistillation(
                temperature=temperature,
                device=self.device
            )
            self.distiller.set_teacher_model(teacher_model)
            self.distiller.set_student_model(optimized_model)
            optimized_model = self.distiller.distill(train_loader, epochs=5)
        
        if self.use_pruning:
            self.pruner = ModelPruning(pruning_amount=pruning_amount)
            optimized_model = self.pruner.prune(optimized_model)
            optimized_model = self.pruner.remove_pruning_reparametrization(optimized_model)
        
        if self.use_quantization:
            self.quantizer = ModelQuantization(quantization_type=quantization_type)
            
            if quantization_type == "static" and calibration_data is not None:
                optimized_model = self.quantizer.static_quantize(
                    optimized_model, calibration_data
                )
            else:
                optimized_model = self.quantizer.dynamic_quantize(optimized_model)
        
        self.optimized_model = optimized_model
        self.optimized_model.to(self.target_device)
        
        return optimized_model
    
    def infer(
        self,
        inputs: torch.Tensor,
        use_optimized: bool = True
    ) -> torch.Tensor:
        model = self.optimized_model if use_optimized and self.optimized_model is not None else self.original_model
        
        if model is None:
            raise ValueError("No model available for inference.")
        
        inputs = inputs.to(self.target_device)
        
        with torch.no_grad():
            outputs = model(inputs)
        
        return outputs
    
    def get_optimization_stats(self) -> Dict[str, Any]:
        stats = {
            'use_quantization': self.use_quantization,
            'use_pruning': self.use_pruning,
            'use_distillation': self.use_distillation,
            'target_device': self.target_device
        }
        
        if self.original_model is not None:
            stats['original_model_size'] = self._get_model_size(self.original_model)
        
        if self.optimized_model is not None:
            stats['optimized_model_size'] = self._get_model_size(self.optimized_model)
        
        if self.pruner is not None and self.optimized_model is not None:
            stats['sparsity'] = self.pruner.get_sparsity(self.optimized_model)
        
        if self.quantizer is not None and self.original_model is not None and self.optimized_model is not None:
            try:
                stats['size_reduction'] = self.quantizer.get_size_reduction()
            except Exception:
                pass
        
        return stats
    
    def _get_model_size(self, model: nn.Module) -> int:
        size = 0
        for param in model.parameters():
            size += param.nelement() * param.element_size()
        for buffer in model.buffers():
            size += buffer.nelement() * buffer.element_size()
        return size
