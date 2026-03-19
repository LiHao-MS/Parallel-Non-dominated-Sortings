# Algorithm Details

This document provides detailed explanations of the two non-dominated sorting algorithms implemented in this package.

## Table of Contents

1. [Background](#background)
2. [Common Three-Stage Design](#common-three-stage-design)
3. [HMP-NDSort](#hmp-ndsort)
4. [ITP-NDSort](#itp-ndsort)
5. [Comparison](#comparison)

## Background

### Non-dominated Sorting

Non-dominated sorting is a fundamental operation in multi-objective evolutionary algorithms (MOEAs). It classifies solutions into different Pareto fronts (non-domination levels) based on their dominance relationships.

**Pareto Dominance:** Solution A dominates solution B if:
1. A is no worse than B in all objectives
2. A is strictly better than B in at least one objective

**Non-dominated Sorting:** Assigns each solution a rank representing its Pareto front:
- Rank 0: Solutions not dominated by any other (Pareto front)
- Rank 1: Solutions dominated only by Rank 0 solutions
- Rank 2: Solutions dominated by Rank 0 or Rank 1 solutions
- And so on...

### GPU Challenges

Traditional non-dominated sorting algorithms face challenges on GPUs:

1. **Dynamic data structures**: Many CPU algorithms use dynamic lists/queues
2. **Irregular memory access**: Comparison patterns are data-dependent
3. **Thread divergence**: Different threads may take different execution paths
4. **Communication overhead**: Synchronization between thread blocks is expensive

## Common Three-Stage Design

Both algorithms in this package follow a three-stage design to address GPU challenges:

### Stage 1: Lexicographical Sorting

**Purpose:** Establish a partial order that simplifies dominance checking.

**Algorithm:**
1. Sort the population by objectives in dictionary order
2. First by objective 1, then by objective 2, etc.

**Benefits:**
- Earlier solutions in the sorted order cannot be dominated by later ones
- Reduces the search space for dominance relationships
- Efficient parallel merge sort available on GPU

**Complexity:**
- Time: O(m · n log n)
- Space: O(m · n)

### Stage 2: Intra-block Merge Sort

**Purpose:** Sort within 1024-element blocks using shared memory.

**Design:**
- Each block processes exactly 1024 solutions (matching CUDA's max threads per block)
- Uses a merge-based approach similar to merge sort
- Leverages warp-level primitives for efficient communication

**Implementation Details:**

1. **Warp-level Sorting (32 threads):**
   - Use `__shfl_sync()` for direct register-to-register communication
   - Process 32 solutions per warp
   - Minimize shared memory usage within warp

2. **Block-level Sorting:**
   - Use shared memory for temporary rank storage
   - Synchronize with `__syncthreads()`
   - Merge results from different warps

3. **Early Termination:**
   - Stop comparison if a solution is found to be dominated
   - Skip comparisons that cannot change the dominance rank

**Illustration:**

```
Block Structure:
+----------------------------------+
|  Solutions: 0-1023               |
|  Each thread handles 1 solution  |
+----------------------------------+
         |
         v
Warp 0: Solutions 0-31
Warp 1: Solutions 32-63
...
Warp 31: Solutions 992-1023
         |
         v
Intra-warp comparison (shuffle)
         |
         v
Inter-warp comparison (shared memory)
```

### Stage 3: Inter-block Processing

**Purpose:** Merge results across blocks for populations > 1024.

**Challenge:** Thread blocks cannot communicate directly. Need special strategies.

Different algorithms use different approaches (see below).

## HMP-NDSort

**Full Name:** Hybrid Merge-based Parallel Non-dominated Sorting

**File:** `src/ndsort_bisplit.cu`

### Strategy

HMP-NDSort extends the merge strategy to inter-block processing with a hybrid two-sub-phase approach:

#### Sub-phase 1: Generate Dominance Records

**Purpose:** Identify dominance relationships between the second half and first half of each group.

**Process:**
1. For each solution in the second half:
   - Compare with all solutions in the first half
   - Record the dominating solution with highest rank
   - Store: `D[i] = argmax{R[j] | solution j dominates i}`

**Benefits:**
- Captures cross-group dominance information
- Provides "highest possible rank" for each solution
- Enables efficient pruning in sub-phase 2

#### Sub-phase 2: Iterative Rank Propagation

**Purpose:** Determine final ranks through iterative refinement.

**Process:**
For each dominance level k:
1. Process only solutions with original rank = k
2. Compare with other solutions in the second half (before current position)
3. Update rank if a new dominator is found
4. Use dominance record D[i] to prune impossible comparisons

**Pruning Rule:**
```
If R[k] < R[D[i]] (dominance record rank):
    Skip comparison with solution k
```

This is valid because if solution k has a lower rank than the recorded dominator, even if k dominates i, it cannot increase i's rank.

### Time Complexity

- **Lexicographical sort:** O(m · n log n)
- **Stage 2 (intra-block):** Effectively scans half the block per thread per step
  - O(m · n²) in worst case, but highly parallel
- **Stage 3 (inter-block):**
  - Sub-phase 1: O(m · n² / 2)
  - Sub-phase 2: O(r · m · n² / 4) where r is max dominance level
  - With pruning: typically much less

**Overall:** O(m · n²) dominated by comparison operations

### Space Complexity

O(m · n) for storing:
- Population data
- Dominance ranks
- Dominance records (D array)
- Indices for lexicographical sort

## ITP-NDSort

**Full Name:** Iterative Tile-based Parallel Non-dominated Sorting

**File:** `src/ndsort_tilewise.cu`

### Motivation

The merge-based approach in HMP-NDSort has theoretical advantages but faces GPU-specific bottlenecks:

1. **Data dependency:** Sub-phase 2 waits for sub-phase 1
2. **Memory access:** Solutions held by single threads access large datasets
3. **Shared memory limits:** Large data exceeds shared memory capacity
4. **Idle loops:** "Loop max dominance level times" may execute empty iterations

ITP-NDSort addresses these by adopting a fundamentally different strategy.

### Strategy

Instead of following the theoretical low-complexity model, ITP-NDSort uses **tile-based iterative processing**:

#### Tile-based Data Partitioning

**Concept:** Divide the population into tiles that fit in shared memory.

```
Population: [0, 1, 2, ..., n-1]
             |     |     |
           Tile 0 Tile 1 ...
           (size b each)
```

**Tile Size Selection:**
- Determined by shared memory capacity
- Supports up to 11 objectives with float64 precision
- Can be increased if fewer objectives or float32 only needed

#### Collaborative Data Loading

**Process:**
1. All threads in a block collaborate to load a tile from global memory to shared memory
2. Each thread loads a portion of the data
3. Synchronize with `__syncthreads()`

**Benefits:**
- Reduces global memory access from O(n²) to O(n²/b)
- Data reused across multiple threads in shared memory
- Coalesced memory access pattern

#### Iterative Refinement

**Algorithm:**
```
Repeat until no rank changes:
    For each individual:
        Load its data to registers
        For each tile (up to current position):
            Load tile to shared memory
            Compare with all solutions in tile
            Update rank if dominated by higher-rank solution
        Synchronize globally
```

**Early Termination:**
- Global flag tracks if any rank changed in current iteration
- Stop immediately if no changes (convergence)
- Typical iterations << maximum dominance level

### Time Complexity

- **Lexicographical sort:** O(m · n log n)
- **Stage 2 (intra-block):** Same as HMP-NDSort
- **Stage 3 (tile-based):** O(r' · m · n²)
  - Where r' is actual iterations needed (≤ r, the max dominance level)
  - Usually r' << r in practice

**Overall:** O(r' · m · n²)

### Space Complexity

O(m · n) for storing:
- Population data
- Dominance ranks
- One tile in shared memory (recycled)

## Comparison

| Aspect | HMP-NDSort | ITP-NDSort |
|--------|-----------|-----------|
| **Primary Strategy** | Hybrid merge with dominance records | Tile-based iterative refinement |
| **Memory Access** | Register-first, then shared | Shared memory optimized |
| **Parallelism** | High theoretical parallelism | High data reuse efficiency |
| **Synchronization** | Between sub-phases | Between iterations |
| **Best For** | Large populations (n > 2048) | Memory-bound problems, high dimensions |
| **Time Complexity** | O(m · n²) | O(r' · m · n²) |
| **Practical Iterations** | r (max dominance level) | r' (usually << r) |
| **Shared Memory** | Moderate usage | Heavy usage (tiles) |
| **Thread Efficiency** | Some threads may idle in sub-phases | All threads active per iteration |

### When to Use Which

**Use HMP-NDSort when:**
- Population size is large (> 2048)
- High parallelism is desired
- Memory bandwidth is not the bottleneck
- Dominance levels are well-distributed

**Use ITP-NDSort when:**
- Memory bandwidth is limited
- Many objectives (high dimensional)
- Dominance levels are concentrated (few fronts)
- Want predictable memory access patterns

### Performance Characteristics

Typical observations:

1. **Small populations (n < 1000):** ITP-NDSort often faster due to better memory patterns
2. **Large populations (n > 5000):** HMP-NDSort scales better
3. **Many objectives (m > 8):** ITP-NDSort's memory efficiency becomes more important
4. **Few fronts (sparse dominance):** ITP-NDSort's early termination is very effective

The provided benchmarking tools (`benchmarks/compare_versions.py`) can help determine the best choice for your specific problem characteristics.
