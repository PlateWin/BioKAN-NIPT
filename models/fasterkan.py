"""
FasterKAN: Fast Kolmogorov-Arnold Network Implementation

This module implements the FasterKAN architecture for efficient function approximation
using learnable spline-based activation functions.

Reference:
    Based on the Kolmogorov-Arnold Networks (KAN) architecture with optimized
    reflectional switch functions for improved computational efficiency.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SplineLinear(nn.Linear):
    """
    Linear layer with specialized weight initialization for spline-based networks.
    
    Args:
        in_features: Size of input features
        out_features: Size of output features  
        init_scale: Scaling factor for Xavier initialization
    """
    def __init__(self, in_features: int, out_features: int, init_scale: float = 0.1, **kw) -> None:
        self.init_scale = init_scale
        super().__init__(in_features, out_features, bias=False, **kw)

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)


class ReflectionalSwitchFunction(nn.Module):
    """
    Reflectional switch function for creating smooth basis functions.
    
    This function creates a grid of basis functions that smoothly activate
    based on the distance from input values to grid points.
    
    Args:
        grid_min: Minimum value of the grid
        grid_max: Maximum value of the grid
        num_grids: Number of grid points
        exponent: Exponent for power function (reserved for future use)
        denominator: Controls smoothness of basis functions (larger = smoother)
    """
    def __init__(
            self,
            grid_min: float = -2.,
            grid_max: float = 2.,
            num_grids: int = 8,
            exponent: int = 2,
            denominator: float = 0.33,
    ):
        super().__init__()
        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.grid = torch.nn.Parameter(grid, requires_grad=False)
        self.denominator = denominator
        self.inv_denominator = 1 / self.denominator

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Basis function activations of shape (batch_size, input_dim, num_grids)
        """
        diff = (x[..., None] - self.grid)
        diff_mul = diff.mul(self.inv_denominator)
        diff_tanh = torch.tanh(diff_mul)
        diff_pow = -diff_tanh.mul(diff_tanh)
        diff_pow += 1
        return diff_pow


class FasterKANLayer(nn.Module):
    """
    Single layer of the FasterKAN network.
    
    Combines layer normalization, reflectional switch functions, and linear
    transformations to create learnable activation functions.
    
    Args:
        input_dim: Dimension of input features
        output_dim: Dimension of output features
        grid_min: Minimum value for basis function grid
        grid_max: Maximum value for basis function grid
        num_grids: Number of basis functions per input dimension
        exponent: Reserved for future use
        denominator: Smoothness parameter for basis functions
        use_base_update: Reserved for future use
        base_activation: Reserved for future use
        spline_weight_init_scale: Initialization scale for spline weights
    """
    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            grid_min: float = -2.,
            grid_max: float = 2.,
            num_grids: int = 8,
            exponent: int = 2,
            denominator: float = 0.33,
            use_base_update: bool = True,
            base_activation=F.silu,
            spline_weight_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.layernorm = nn.LayerNorm(input_dim)
        self.rbf = ReflectionalSwitchFunction(grid_min, grid_max, num_grids, exponent, denominator)
        self.spline_linear = SplineLinear(input_dim * num_grids, output_dim, spline_weight_init_scale)

    def forward(self, x, time_benchmark=False):
        """
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            time_benchmark: If True, skip layer normalization for benchmarking
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        if not time_benchmark:
            spline_basis = self.rbf(self.layernorm(x)).view(x.shape[0], -1)
        else:
            spline_basis = self.rbf(x).view(x.shape[0], -1)
        
        ret = self.spline_linear(spline_basis)
        return ret


class FasterKAN(nn.Module):
    """
    FasterKAN: Fast Kolmogorov-Arnold Network
    
    A neural network architecture that uses learnable activation functions
    based on spline basis functions, following the KAN framework.
    
    Args:
        layers_hidden: List of layer dimensions, e.g., [input_dim, hidden1, hidden2, output_dim]
        grid_min: Minimum value for basis function grid
        grid_max: Maximum value for basis function grid
        num_grids: Number of basis functions per input dimension
        exponent: Reserved for future use
        denominator: Smoothness parameter for basis functions
        use_base_update: Reserved for future use
        base_activation: Reserved for future use
        spline_weight_init_scale: Initialization scale for spline weights
        
    Example:
        >>> model = FasterKAN([5, 64, 32, 1])  # 5 inputs, 2 hidden layers, 1 output
        >>> x = torch.randn(32, 5)  # batch of 32 samples
        >>> y = model(x)  # shape: (32, 1)
    """
    def __init__(
            self,
            layers_hidden: List[int],
            grid_min: float = -2.,
            grid_max: float = 2.,
            num_grids: int = 8,
            exponent: int = 2,
            denominator: float = 0.33,
            use_base_update: bool = True,
            base_activation=F.silu,
            spline_weight_init_scale: float = 0.667,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            FasterKANLayer(
                in_dim, out_dim,
                grid_min=grid_min,
                grid_max=grid_max,
                num_grids=num_grids,
                exponent=exponent,
                denominator=denominator,
                use_base_update=use_base_update,
                base_activation=base_activation,
                spline_weight_init_scale=spline_weight_init_scale,
            ) for in_dim, out_dim in zip(layers_hidden[:-1], layers_hidden[1:])
        ])

    def forward(self, x):
        """
        Forward pass through all layers.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        for layer in self.layers:
            x = layer(x)
        return x
