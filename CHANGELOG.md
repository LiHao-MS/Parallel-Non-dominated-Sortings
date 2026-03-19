# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [1.1.0] - 2025-03

### Added
- Initial open-source release
- Two CUDA implementations of non-dominated sorting:
  - **HMP-NDSort** (Hybrid Merge-based Parallel): High parallelism with optimized memory access
  - **ITP-NDSort** (Iterative Tile-based Parallel): Tile-based processing maximizing shared memory usage
- PyTorch bindings for easy integration
- Comprehensive benchmarking suite against existing libraries (EvoX, Pymoo)
- Visualization scripts for performance analysis
- Support for up to 11 objectives with float64 precision

### Features
- Three-stage algorithm design:
  1. Lexicographical sorting
  2. Intra-block merge sort (1024 elements per block)
  3. Inter-block processing with different strategies
- Warp-level primitives for intra-warp communication
- Shared memory optimization for reduced global memory access
- Early termination strategies to avoid unnecessary comparisons
- Automatic CUDA architecture detection

### Technical Details
- Time Complexity:
  - HMP-NDSort: O(m · n log n) for sorting + O(m · n²) for merging
  - ITP-NDSort: O(r · m · n²), where r is the maximum dominance level
- Space Complexity: O(m · n) for both algorithms
- Target: Multi-objective optimization problems with up to 11 objectives

## [1.0.0] - 2024-12

### Internal
- Research prototype for thesis development
- Initial CUDA kernel implementations
- Basic correctness verification
