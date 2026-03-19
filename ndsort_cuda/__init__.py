"""
GPU-Accelerated Non-dominated Sorting Algorithms

This package provides CUDA implementations of non-dominated sorting algorithms:
- HMP-NDSort (Hybrid Merge-based Parallel): Optimized for high parallelism
- ITP-NDSort (Iterative Tile-based Parallel): Optimized for shared memory usage

Example:
    >>> import torch
    >>> import ndsort_cuda as ndsort
    >>> population = torch.rand(1000, 5, device='cuda')
    >>> ranks = ndsort.ndsort_hmp(population)
"""

from . import _version

__version__ = _version.__version__
__author__ = _version.__author__

# Try to import CUDA extensions
try:
    from . import ndsort_bisplit as _hmp_module
    _HMP_AVAILABLE = True
except ImportError:
    _HMP_AVAILABLE = False

try:
    from . import ndsort_tilewise as _itp_module
    _ITP_AVAILABLE = True
except ImportError:
    _ITP_AVAILABLE = False


def ndsort_hmp(population):
    """
    HMP-NDSort: Hybrid Merge-based Parallel Non-dominated Sorting
    
    Optimized for high parallelism with hybrid merge strategy.
    Generally faster for larger populations.
    
    Args:
        population (torch.Tensor): Population tensor of shape (n_objectives, n_samples)
                                   or (n_samples, n_objectives). Must be contiguous and 
                                   on CUDA device.
    
    Returns:
        torch.Tensor: Dominance ranks (non-domination levels) for each individual
    
    Raises:
        ImportError: If the CUDA extension is not built
        RuntimeError: If input is not on CUDA or not contiguous
    
    Example:
        >>> import torch
        >>> pop = torch.rand(5, 1000, device='cuda')  # 5 objectives, 1000 samples
        >>> ranks = ndsort_hmp(pop)
        >>> print(f"Max rank: {ranks.max().item()}")
    """
    if not _HMP_AVAILABLE:
        raise ImportError(
            "HMP-NDSort (ndsort_bisplit) module is not available. "
            "Please rebuild the package with CUDA support."
        )
    return _hmp_module.ndsort_cuda(population)


def ndsort_itp(population):
    """
    ITP-NDSort: Iterative Tile-based Parallel Non-dominated Sorting
    
    Optimized for GPU shared memory with tile-based processing.
    Better memory access patterns for certain problem sizes.
    
    Args:
        population (torch.Tensor): Population tensor of shape (n_objectives, n_samples)
                                   or (n_samples, n_objectives). Must be contiguous and 
                                   on CUDA device.
    
    Returns:
        torch.Tensor: Dominance ranks (non-domination levels) for each individual
    
    Raises:
        ImportError: If the CUDA extension is not built
        RuntimeError: If input is not on CUDA or not contiguous
    
    Example:
        >>> import torch
        >>> pop = torch.rand(1000, 5, device='cuda').T  # 1000 samples, 5 objectives
        >>> ranks = ndsort_itp(pop)
    """
    if not _ITP_AVAILABLE:
        raise ImportError(
            "ITP-NDSort (ndsort_tilewise) module is not available. "
            "Please rebuild the package with CUDA support."
        )
    return _itp_module.ndsort_cuda(population)


def ndsort(population, algorithm='auto'):
    """
    Unified interface for non-dominated sorting
    
    Args:
        population (torch.Tensor): Population tensor on CUDA device
        algorithm (str): Algorithm to use. Options:
            - 'auto': Automatically select based on problem size
            - 'hmp': HMP-NDSort (hybrid merge-based)
            - 'itp': ITP-NDSort (iterative tile-based)
    
    Returns:
        torch.Tensor: Dominance ranks
    """
    if algorithm == 'auto':
        # Auto-selection: HMP generally performs better for larger populations
        # ITP may be better for smaller populations or high-dimensional problems
        n_samples = population.shape[1] if population.dim() == 2 else population.shape[0]
        if n_samples >= 2048 and _HMP_AVAILABLE:
            return ndsort_hmp(population)
        elif _ITP_AVAILABLE:
            return ndsort_itp(population)
        else:
            return ndsort_hmp(population)
    elif algorithm == 'hmp':
        return ndsort_hmp(population)
    elif algorithm == 'itp':
        return ndsort_itp(population)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Choose from 'auto', 'hmp', 'itp'.")


# Export availability flags
__all__ = [
    'ndsort',
    'ndsort_hmp',
    'ndsort_itp',
    '__version__',
    '__author__',
]
