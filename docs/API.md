# API Documentation

## Overview

The `ndsort-cuda` package provides two CUDA-accelerated implementations of non-dominated sorting:

- `ndsort_hmp()`: HMP-NDSort (Hybrid Merge-based Parallel)
- `ndsort_itp()`: ITP-NDSort (Iterative Tile-based Parallel)

Both functions have the same interface and produce equivalent results.

## Unified Interface

### `ndsort_cuda.ndsort(population, algorithm='auto')`

Unified interface that automatically selects or explicitly uses a specific algorithm.

**Parameters:**
- `population` (torch.Tensor): Input population tensor
  - Shape: `(n_objectives, n_samples)` or `(n_samples, n_objectives)`
  - Must be on CUDA device
  - Must be contiguous in memory
- `algorithm` (str): Algorithm selection:
  - `'auto'`: Automatically choose based on problem size
  - `'hmp'`: Use HMP-NDSort
  - `'itp'`: Use ITP-NDSort

**Returns:**
- `torch.Tensor`: Dominance ranks for each individual, shape `(n_samples,)`

**Example:**
```python
import torch
import ndsort_cuda

# Population with 1000 individuals, 5 objectives
pop = torch.rand(1000, 5, device='cuda')

# Auto-select algorithm
ranks = ndsort_cuda.ndsort(pop.T.contiguous())

# Explicitly use HMP-NDSort
ranks = ndsort_cuda.ndsort(pop.T.contiguous(), algorithm='hmp')
```

## Individual Algorithms

### `ndsort_cuda.ndsort_hmp(population)`

HMP-NDSort (Hybrid Merge-based Parallel Non-dominated Sorting)

**Characteristics:**
- Three-stage design: lexicographical sort + intra-block merge + hybrid inter-block processing
- Two sub-phases in the third stage for maximum parallelism
- Early termination when dominance changes won't affect current solution

**Best for:**
- Large populations (> 2048 individuals)
- When high parallelism is desired

**Time Complexity:**
- O(m · n log n) for sorting + O(m · n²) for merging
- Where m = number of objectives, n = population size

**Example:**
```python
import torch
import ndsort_cuda

pop = torch.rand(5000, 5, device='cuda')
ranks = ndsort_cuda.ndsort_hmp(pop.T.contiguous())
```

### `ndsort_cuda.ndsort_itp(population)`

ITP-NDSort (Iterative Tile-based Parallel Non-dominated Sorting)

**Characteristics:**
- Tile-based data partitioning to maximize shared memory usage
- Collaborative data loading from global to shared memory
- Iterative refinement with early termination

**Best for:**
- Medium-sized populations
- High-dimensional problems (many objectives)
- When memory bandwidth is a bottleneck

**Time Complexity:**
- O(r · m · n²), where r is the maximum dominance level
- Where m = number of objectives, n = population size

**Example:**
```python
import torch
import ndsort_cuda

pop = torch.rand(1000, 10, device='cuda')
ranks = ndsort_cuda.ndsort_itp(pop.T.contiguous())
```

## Low-level Modules

For advanced users, the individual CUDA extension modules are also available:

### `ndsort_cuda.ndsort_bisplit`

HMP-NDSort module with direct PyTorch binding.

**Function:** `ndsort_cuda(population)`

```python
from ndsort_cuda import ndsort_bisplit
import torch

pop = torch.rand(1000, 5, device='cuda')
ranks = ndsort_bisplit.ndsort_cuda(pop.T.contiguous())
```

### `ndsort_cuda.ndsort_tilewise`

ITP-NDSort module with direct PyTorch binding.

**Function:** `ndsort_cuda(population)`

```python
from ndsort_cuda import ndsort_tilewise
import torch

pop = torch.rand(1000, 5, device='cuda')
ranks = ndsort_tilewise.ndsort_cuda(pop.T.contiguous())
```

## Input Requirements

### Tensor Shape

The input tensor should be 2D with shape `(n_objectives, n_samples)`:

```python
# Correct: 5 objectives, 1000 individuals
pop = torch.rand(5, 1000, device='cuda')
ranks = ndsort_cuda.ndsort_hmp(pop)

# Or transpose if you have (n_samples, n_objectives)
pop = torch.rand(1000, 5, device='cuda')
ranks = ndsort_cuda.ndsort_hmp(pop.T.contiguous())
```

### Memory Layout

The tensor must be **contiguous** in memory:

```python
pop = torch.rand(1000, 5, device='cuda')

# Check contiguity
print(pop.is_contiguous())  # True

# If not contiguous, make it so
if not pop.is_contiguous():
    pop = pop.contiguous()

# Or use .T.contiguous() for transposition
ranks = ndsort_cuda.ndsort_hmp(pop.T.contiguous())
```

### Device

The tensor must be on a **CUDA device**:

```python
# Correct: tensor on GPU
pop = torch.rand(1000, 5, device='cuda')

# Incorrect: tensor on CPU
pop = torch.rand(1000, 5)  # This will raise an error
```

## Output

The output is a 1D tensor of integers representing the dominance rank (non-domination level) of each individual:

- Rank 0: Non-dominated front (Pareto front)
- Rank 1: Dominated only by Rank 0 individuals
- Rank 2: Dominated by Rank 0 or Rank 1 individuals
- And so on...

```python
pop = torch.rand(1000, 5, device='cuda')
ranks = ndsort_cuda.ndsort_hmp(pop.T.contiguous())

print(ranks.shape)  # torch.Size([1000])
print(ranks.dtype)  # torch.int32

# Count individuals per front
from collections import Counter
front_counts = Counter(ranks.cpu().numpy())
print(f"Front sizes: {dict(sorted(front_counts.items()))}")
```

## Error Handling

The functions will raise errors for invalid inputs:

```python
# Not on CUDA - raises RuntimeError
pop_cpu = torch.rand(1000, 5)
ndsort_cuda.ndsort_hmp(pop_cpu.T.contiguous())  # Error!

# Not contiguous - raises RuntimeError
pop = torch.rand(1000, 5, device='cuda')[::2]  # Strided tensor
ndsort_cuda.ndsort_hmp(pop.T)  # Error!

# Wrong dimensions - raises RuntimeError
pop_1d = torch.rand(1000, device='cuda')
ndsort_cuda.ndsort_hmp(pop_1d)  # Error!
```

## Performance Tips

1. **Use appropriate algorithm**: For populations > 2048, HMP-NDSort is generally faster.

2. **Ensure contiguity**: Always use `.contiguous()` after transpose operations.

3. **Batch operations**: Process multiple populations in sequence rather than individually:
   ```python
   for pop in populations:
       ranks = ndsort_cuda.ndsort_hmp(pop.T.contiguous())
       # Process ranks...
   ```

4. **Warmup**: For timing measurements, include warmup iterations:
   ```python
   for _ in range(5):  # Warmup
       _ = ndsort_cuda.ndsort_hmp(dummy_pop)
   torch.cuda.synchronize()
   # Now time the actual execution
   ```

5. **Memory management**: Clear intermediate results if not needed:
   ```python
   ranks = ndsort_cuda.ndsort_hmp(pop.T.contiguous())
   del pop  # Free memory if population is no longer needed
   torch.cuda.empty_cache()
   ```
