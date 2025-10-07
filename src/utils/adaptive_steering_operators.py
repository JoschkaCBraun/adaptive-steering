"""
Adaptive steering operators for threshold-based steering vector application.

This module provides operators that dynamically adjust steering strength based on
the current activation's projection onto the difference-of-means line (kappa).
"""

from typing import Dict, List, Optional
import torch
from torch import Tensor
from steering_vectors.steering_vector import PatchDeltaOperator


def create_adaptive_threshold_operator(
    positive_activations: Dict[int, List[Tensor]],
    negative_activations: Dict[int, List[Tensor]],
    threshold: float = 1.0,
    base_multiplier: float = 1.0,
    layer: int = None,
    min_steering_strength: float = 0.0,
    max_steering_strength: float = 5.0
) -> PatchDeltaOperator:
    """
    Creates an operator that adaptively adjusts steering strength based on kappa projection.
    
    This operator calculates the kappa (feature expression strength) of the current
    activation and adjusts the steering vector strength to reach a target threshold.
    If the activation already exceeds the threshold, no steering is applied.
    
    Args:
        positive_activations: Dictionary mapping layer indices to lists of positive training activations
        negative_activations: Dictionary mapping layer indices to lists of negative training activations
        threshold: Target kappa value to achieve (default: 1.0)
        base_multiplier: The multiplier already applied to the steering vector (default: 1.0)
        layer: The specific layer index to operate on
        min_steering_strength: Minimum allowed adaptive multiplier (default: 0.0)
        max_steering_strength: Maximum allowed adaptive multiplier (default: 5.0)
        
    Returns:
        PatchDeltaOperator: An operator function for use with SteeringVector.apply()
    """
    
    if layer is None:
        raise ValueError("Layer index must be specified for adaptive steering")
    
    if layer not in positive_activations or layer not in negative_activations:
        raise ValueError(f"Layer {layer} not found in training activations")
    
    # Pre-compute statistics from training data for efficiency
    pos_acts = torch.stack(positive_activations[layer])
    neg_acts = torch.stack(negative_activations[layer])
    
    # Compute means and steering direction
    pos_mean = torch.mean(pos_acts, dim=0)
    neg_mean = torch.mean(neg_acts, dim=0)
    steering_direction = pos_mean - neg_mean
    mu_center = (pos_mean + neg_mean) / 2
    
    # Normalized steering vector for kappa calculation
    steering_norm_sq = torch.dot(steering_direction, steering_direction)
    s_hat = steering_direction / steering_norm_sq
    
    def adaptive_operator(original_activation: Tensor, target_steering: Tensor) -> Tensor:
        """
        Applies adaptive steering based on current activation's kappa.
        
        Args:
            original_activation: Current model activation [batch, seq_len, hidden_dim]
            target_steering: Pre-multiplied steering vector [1, 1, hidden_dim]
            
        Returns:
            Tensor: Delta to add to activation (may be zero if no steering needed)
        """
        
        # Get the raw steering vector by dividing out the base multiplier
        # Note: target_steering is already multiplied by base_multiplier
        if base_multiplier != 0:
            raw_steering = target_steering / base_multiplier
        else:
            raw_steering = target_steering
        
        # Move everything to the same device
        device = original_activation.device
        raw_steering = raw_steering.to(device)
        steering_direction_dev = steering_direction.to(device)
        mu_center_dev = mu_center.to(device)
        s_hat_dev = s_hat.to(device)
        
        # Handle different activation shapes
        # For generation, we typically get [batch, seq_len, hidden_dim]
        if len(original_activation.shape) == 3:
            batch_size, seq_len, hidden_dim = original_activation.shape
            
            # Calculate kappa for each position in the sequence
            # We'll use the mean activation across the sequence for now
            # This could be modified to do per-token adaptive steering
            act_for_kappa = original_activation.mean(dim=1)  # [batch, hidden_dim]
        else:
            # Handle 2D case [batch, hidden_dim]
            act_for_kappa = original_activation
            batch_size = act_for_kappa.shape[0]
        
        # Calculate current kappa using the formula:
        # proj_κ(A) = 2 * (proj_s(A) - μ_center) · ŝ
        
        # Project activation onto steering direction
        # proj_s(A) = (A · s / ||s||²) * s
        projection_coeff = torch.matmul(act_for_kappa, steering_direction_dev) / steering_norm_sq
        projected = projection_coeff.unsqueeze(-1) * steering_direction_dev
        
        # Calculate kappa
        kappa = 2 * torch.sum((projected - mu_center_dev) * s_hat_dev, dim=-1)
        
        # Take mean kappa across batch
        mean_kappa = kappa.mean().item()
        
        # Check if we need to steer
        if mean_kappa >= threshold:
            # Already above threshold, no steering needed
            return torch.zeros_like(target_steering)
        
        # Calculate required change in kappa
        required_delta_kappa = threshold - mean_kappa
        
        # The change in kappa from adding λ*s is approximately:
        # Δκ ≈ 2λ * ||s||²
        # So we need: λ = Δκ / (2 * ||s||²)
        
        # Calculate adaptive multiplier
        required_lambda = required_delta_kappa / (2 * steering_norm_sq.item())
        
        # Clamp to allowed range
        required_lambda = max(min_steering_strength, min(required_lambda, max_steering_strength))
        
        # Since target_steering is already multiplied by base_multiplier,
        # we need to scale relative to that
        if base_multiplier != 0:
            adaptive_scale = required_lambda / base_multiplier
        else:
            adaptive_scale = required_lambda
        
        # Return the adaptively scaled steering vector
        return adaptive_scale * target_steering
    
    return adaptive_operator


def create_per_token_adaptive_operator(
    positive_activations: Dict[int, List[Tensor]],
    negative_activations: Dict[int, List[Tensor]],
    threshold: float = 1.0,
    base_multiplier: float = 1.0,
    layer: int = None,
    min_steering_strength: float = 0.0,
    max_steering_strength: float = 5.0
) -> PatchDeltaOperator:
    """
    Creates an operator that applies different steering strengths per token.
    
    This variant calculates kappa independently for each token position and
    applies adaptive steering on a per-token basis.
    
    Args:
        Same as create_adaptive_threshold_operator
        
    Returns:
        PatchDeltaOperator: An operator for per-token adaptive steering
    """
    
    if layer is None:
        raise ValueError("Layer index must be specified for adaptive steering")
    
    if layer not in positive_activations or layer not in negative_activations:
        raise ValueError(f"Layer {layer} not found in training activations")
    
    # Pre-compute statistics
    pos_acts = torch.stack(positive_activations[layer])
    neg_acts = torch.stack(negative_activations[layer])
    
    pos_mean = torch.mean(pos_acts, dim=0)
    neg_mean = torch.mean(neg_acts, dim=0)
    steering_direction = pos_mean - neg_mean
    mu_center = (pos_mean + neg_mean) / 2
    
    steering_norm_sq = torch.dot(steering_direction, steering_direction)
    s_hat = steering_direction / steering_norm_sq
    
    def per_token_operator(original_activation: Tensor, target_steering: Tensor) -> Tensor:
        """
        Applies adaptive steering independently for each token.
        """
        
        if base_multiplier != 0:
            raw_steering = target_steering / base_multiplier
        else:
            raw_steering = target_steering
        
        # Move to device
        device = original_activation.device
        raw_steering = raw_steering.to(device)
        steering_direction_dev = steering_direction.to(device)
        mu_center_dev = mu_center.to(device)
        s_hat_dev = s_hat.to(device)
        
        if len(original_activation.shape) != 3:
            # Fall back to standard adaptive operator for non-sequence inputs
            return create_adaptive_threshold_operator(
                positive_activations, negative_activations, threshold,
                base_multiplier, layer, min_steering_strength, max_steering_strength
            )(original_activation, target_steering)
        
        batch_size, seq_len, hidden_dim = original_activation.shape
        
        # Calculate kappa for each token position
        # Reshape to [batch * seq_len, hidden_dim] for easier computation
        act_flat = original_activation.reshape(-1, hidden_dim)
        
        # Project each token's activation
        projection_coeff = torch.matmul(act_flat, steering_direction_dev) / steering_norm_sq
        projected = projection_coeff.unsqueeze(-1) * steering_direction_dev
        
        # Calculate kappa for each token
        kappa = 2 * torch.sum((projected - mu_center_dev) * s_hat_dev, dim=-1)
        kappa = kappa.reshape(batch_size, seq_len)
        
        # Calculate adaptive scale for each token
        adaptive_scales = torch.zeros_like(kappa)
        
        for i in range(seq_len):
            token_kappa = kappa[:, i].mean().item()
            
            if token_kappa < threshold:
                required_delta = threshold - token_kappa
                required_lambda = required_delta / (2 * steering_norm_sq.item())
                required_lambda = max(min_steering_strength, min(required_lambda, max_steering_strength))
                
                if base_multiplier != 0:
                    adaptive_scales[:, i] = required_lambda / base_multiplier
                else:
                    adaptive_scales[:, i] = required_lambda
        
        # Apply per-token scaling
        # Reshape adaptive_scales to match steering vector dimensions
        scales_expanded = adaptive_scales.unsqueeze(-1)  # [batch, seq_len, 1]
        
        # Since target_steering is [1, 1, hidden_dim], we need to broadcast properly
        return scales_expanded * target_steering
    
    return per_token_operator