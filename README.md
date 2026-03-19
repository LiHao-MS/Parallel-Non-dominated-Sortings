# GPU-Accelerated Non-dominated Sorting Algorithms

[中文](#基于gpu加速的非支配排序算法) | English

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![CUDA 11.0+](https://img.shields.io/badge/CUDA-11.0+-green.svg)](https://developer.nvidia.com/cuda-downloads)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

High-performance CUDA implementations of non-dominated sorting algorithms for multi-objective optimization. This repository provides two GPU-accelerated algorithms with PyTorch bindings.

## Algorithms

### 1. HMP-NDSort (Hybrid Merge-based Parallel NDSort)

**File:** `src/ndsort_bisplit.cu`

A hybrid merge-based parallel algorithm that achieves high parallelism through optimized memory access patterns. The algorithm extends the efficient merge strategy to GPU platforms while addressing the challenges of dynamic data manipulation.

**Key Features:**
- Three-stage design with lexicographical sort, intra-block merge, and hybrid inter-block processing
- Two sub-phases in the third stage to maximize parallelism:
  - Phase 1: Generate intermediate dominance records
  - Phase 2: Iterative dominance level propagation with pruning
- Early termination when dominance level changes cannot affect the current solution

**Complexity:**
- Time: O(m · n log n) for sorting + O(m · n²) for merging
- Space: O(m · n)

### 2. ITP-NDSort (Iterative Tile-based Parallel NDSort)

**File:** `src/ndsort_tilewise.cu`

A tile-based iterative algorithm optimized for GPU hardware characteristics. Instead of following the theoretical low-complexity model, ITP-NDSort adopts tile-based processing to maximize shared memory utilization.

**Key Features:**
- Tile-based data partitioning to fit shared memory capacity
- Collaborative data loading from global to shared memory
- Iterative refinement with early termination when no dominance level changes
- Optimized for up to 11 objectives with float64 precision

**Complexity:**
- Time: O(r · m · n²), where r is the maximum dominance level
- Space: O(m · n)

## Algorithm Design

Both algorithms follow a **three-stage design**:

### Stage 1: Lexicographical Sorting
Sort the population based on objectives in dictionary order. Solutions appearing earlier cannot be dominated by later ones.

### Stage 2: Intra-block Merge Sort
Each 1024-element block is sorted independently using:
- **Warp-level primitives** (32 threads) for intra-warp communication
- **Shared memory** for temporary rank storage
- **Block-level functions** for global comparisons
- **Early exit** when solutions are determined to be non-dominating

### Stage 3: Inter-block Processing
Different strategies for handling groups larger than 1024:
- **HMP-NDSort**: Hybrid merge with dominance record generation and level-by-level propagation
- **ITP-NDSort**: Iterative tile-based processing with collaborative memory loading

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA Toolkit 11.0+ (12.0+ recommended)
- GCC/G++ with C++20 support

### Install from Source

```bash
git clone https://github.com/LiHao-MS/Parallel-Non-dominated-Sortings.git
cd graduation

# Install with pip
pip install . --no-build-isolation

# Or with MAX_JOBS for parallel build (may need adjustment based on your system)
MAX_JOBS=4 pip install . --no-build-isolation
```

### Install with Benchmark Dependencies

```bash
pip install -e ".[benchmark]" --no-build-isolation
```

## Quick Start

```python
import torch
import ndsort_cuda

# Generate random population: (n_samples, n_objectives)
population = torch.rand(1000, 5, device='cuda')  # 1000 individuals, 5 objectives

# Use HMP-NDSort (generally faster for larger populations)
ranks = ndsort_cuda.ndsort_hmp(population.T.contiguous())

# Or use ITP-NDSort (optimized for GPU shared memory)
ranks = ndsort_cuda.ndsort_itp(population.T.contiguous())

print(f"Dominance ranks shape: {ranks.shape}")
print(f"Max rank (number of fronts): {ranks.max().item()}")
```

### Using Individual Modules

```python
import torch
import ndsort_bisplit  # HMP-NDSort
import ndsort_tilewise  # ITP-NDSort

population = torch.rand(1000, 5, device='cuda')

# HMP-NDSort
ranks_hmp = ndsort_bisplit.ndsort_cuda(population.T.contiguous())

# ITP-NDSort  
ranks_itp = ndsort_tilewise.ndsort_cuda(population.T.contiguous())

# Verify results are consistent
assert torch.allclose(ranks_hmp, ranks_itp)
```

## Benchmarking

### Compare Algorithm Versions

```bash
make benchmark
# Or directly
python benchmarks/compare_versions.py
```

Results will be saved to `data/cuda/benchmark_results.json`.

### Compare with Baselines (EvoX, Pymoo)

```bash
make benchmark-baselines
# Or directly
python benchmarks/compare_baselines.py
```

### Visualize Results

```bash
# Speedup plots
make plot-speedup

# Log-scale time plots
make plot-logtime
```

## Testing

### Correctness Verification

```bash
make test-correctness
# Or
python tests/test_correctness.py
```

### Performance Test

```bash
make test-performance
# Or
python tests/test_performance.py
```

## Project Structure

```
.
├── src/                      # CUDA source files
│   ├── ndsort_bisplit.cu    # HMP-NDSort implementation
│   ├── ndsort_tilewise.cu   # ITP-NDSort implementation
│   ├── ndsort_cuda.cpp      # PyTorch binding
│   └── include/
│       ├── ndsort_cuda.h
│       └── utils.h
├── ndsort_cuda/             # Python package
│   ├── __init__.py          # Unified interface
│   └── _version.py
├── tests/                   # Test suite
│   ├── test_correctness.py
│   └── test_performance.py
├── benchmarks/              # Benchmark scripts
│   ├── compare_versions.py
│   └── compare_baselines.py
├── scripts/                 # Utility scripts
│   └── visualization/       # Plotting scripts
├── docs/                    # Documentation
├── setup.py                 # Build configuration
├── pyproject.toml          # Project metadata
├── Makefile                # Convenient commands
└── README.md               # This file
```

## Performance

Typical speedups compared to CPU-based implementations (EvoX on GPU, Pymoo on CPU):

- **vs EvoX (GPU)**: 2-5x faster depending on population size and objective count
- **vs Pymoo (CPU)**: 100-1000x faster for large populations

See `benchmarks/` directory for detailed performance analysis.

## Limitations

- Supports up to 11 objectives (design choice for reasonable dominance density)
- Optimized for float32; float64 supported but slower
- Best performance with population sizes that are multiples of 1024

## Citation

### Citing the Thesis

If you want to cite the algorithms and methodology described in the thesis:

```bibtex
@mastersthesis{li2025thesis,
  title={Research on GPU-accelerated Large Population Multi-objective Evolutionary Algorithms},
  author={Li, Hao},
  school={Southern University of Science and Technology},
  year={2025},
  address={Shenzhen, China},
  type={Master's Thesis},
  url={https://github.com/LiHao-MS/Parallel-Non-dominated-Sortings}
}
```

### Citing the Software

If you use this software in your research:

```bibtex
@software{li2025gpu_ndsort,
  title={GPU-Accelerated Non-dominated Sorting Algorithms},
  author={Li, Hao and Wu, Zhihong},
  year={2025},
  url={https://github.com/LiHao-MS/Parallel-Non-dominated-Sortings}
}
```

Or use the [CITATION.cff](CITATION.cff) file in this repository.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This work was developed as part of a graduation thesis on GPU-accelerated multi-objective evolutionary algorithms.

---

# 基于GPU加速的非支配排序算法

高性能 CUDA 非支配排序算法实现，包含两种针对 GPU 硬件特性优化的算法。

## 算法介绍

### 1. HMP-NDSort (基于混合归并的并行非支配排序)

**文件:** `src/ndsort_bisplit.cu`

基于混合归并策略的并行算法，通过优化的内存访问模式实现高度并行。

**主要特点:**
- 三阶段设计：字典序排序、块内归并、混合块间处理
- 第三阶段分为两个子阶段最大化并行度
- 当支配等级变化不影响当前解时提前终止

**复杂度:**
- 时间: O(m · n log n) 排序 + O(m · n²) 归并
- 空间: O(m · n)

### 2. ITP-NDSort (基于迭代分块的并行非支配排序)

**文件:** `src/ndsort_tilewise.cu`

针对 GPU 硬件特性优化的分块迭代算法，最大化共享内存利用率。

**主要特点:**
- 基于分块的数据划分，适应共享内存容量
- 协作式数据加载减少全局内存访问
- 迭代精化，无变化时提前终止
- 支持最多 11 个目标，float64 精度

**复杂度:**
- 时间: O(r · m · n²)，r 为最大支配等级
- 空间: O(m · n)

## 算法设计

两种算法均采用**三阶段设计**:

### 第一阶段: 字典序排序
按目标值字典序对种群排序，靠前的解不会被靠后的解支配。

### 第二阶段: 块内归并排序
每 1024 个元素的块独立排序:
- 使用 **Warp级原语** (32线程) 进行线程束内通信
- 使用 **共享内存** 存储临时等级
- 使用 **块级函数** 完成全局比较
- **提前退出** 机制避免不必要的比较

### 第三阶段: 块间处理
处理超过 1024 个元素的组:
- **HMP-NDSort**: 混合归并，生成支配记录并逐层传播
- **ITP-NDSort**: 迭代分块处理，协作式内存加载

## 安装

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA Toolkit 11.0+ (推荐 12.0+)
- 支持 C++20 的 GCC/G++

### 源码安装

```bash
git clone https://github.com/LiHao-MS/Parallel-Non-dominated-Sortings.git
cd graduation

pip install . --no-build-isolation
```

## 快速开始

```python
import torch
import ndsort_cuda

# 生成随机种群: (样本数, 目标数)
population = torch.rand(1000, 5, device='cuda')  # 1000个体，5个目标

# 使用 HMP-NDSort (通常对大种群更快)
ranks = ndsort_cuda.ndsort_hmp(population.T.contiguous())

# 或使用 ITP-NDSort (针对GPU共享内存优化)
ranks = ndsort_cuda.ndsort_itp(population.T.contiguous())

print(f"支配等级形状: {ranks.shape}")
print(f"最大等级 (前沿面数): {ranks.max().item()}")
```

## 引用

### 引用论文

如果您想引用论文中描述的算法和方法:

```bibtex
@mastersthesis{li2025thesis,
  title={GPU加速的大种群多目标演化算法研究},
  author={李浩},
  school={南方科技大学},
  year={2025},
  address={中国, 深圳},
  type={硕士学位论文},
  url={https://github.com/LiHao-MS/Parallel-Non-dominated-Sortings}
}
```

### 引用软件

如果您在研究中使用了本代码:

```bibtex
@software{li2025gpu_ndsort,
  title={GPU-Accelerated Non-dominated Sorting Algorithms},
  author={Li, Hao and Wu, Zhihong},
  year={2025},
  url={https://github.com/LiHao-MS/Parallel-Non-dominated-Sortings}
}
```

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。
