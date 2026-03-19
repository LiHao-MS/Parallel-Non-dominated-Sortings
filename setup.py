"""
Setup configuration for ndsort-cuda package.

Builds CUDA extensions for HMP-NDSort and ITP-NDSort algorithms.
"""

import os
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Project root directory
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
INCLUDE_DIRS = [os.path.join(ROOT_DIR, "src", "include")]

# CUDA architecture settings
if "TORCH_CUDA_ARCH_LIST" not in os.environ:
    try:
        import torch
        if not torch.cuda.is_available():
            # Default architectures for build without GPU
            os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0;7.5;8.0;8.6;8.9;9.0"
    except ImportError:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0;7.5;8.0;8.6;8.9;9.0"


def make_cuda_ext(name, sources):
    """Create a CUDA extension module."""
    return CUDAExtension(
        name=name,
        sources=sources,
        include_dirs=INCLUDE_DIRS,
        extra_compile_args={
            "cxx": ["-std=c++20", "-O3"],
            "nvcc": [
                "-std=c++20",
                "-O3",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
            ],
        },
    )


# Define CUDA extensions
# The modules are built into the ndsort_cuda package namespace
cuda_extensions = [
    make_cuda_ext(
        "ndsort_cuda.ndsort_bisplit",
        ["src/ndsort_cuda.cpp", "src/ndsort_bisplit.cu"]
    ),
    make_cuda_ext(
        "ndsort_cuda.ndsort_tilewise",
        ["src/ndsort_cuda.cpp", "src/ndsort_tilewise.cu"]
    ),
]

setup(
    name="ndsort-cuda",
    version="1.1.0",
    author="Hao Li, Zhihong Wu",
    author_email="lh_cse@163.com",
    description="High-performance GPU-accelerated Non-dominated Sorting",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/LiHao-MS/Parallel-Non-dominated-Sortings",
    packages=find_packages(),
    ext_modules=cuda_extensions,
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.20.0",
    ],
    extras_require={
        "benchmark": [
            "evox>=1.0.0",
            "pymoo>=0.6.0",
            "pandas>=1.3.0",
            "matplotlib>=3.4.0",
            "seaborn>=0.11.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: C++",
        "Programming Language :: CUDA",
    ],
    keywords=[
        "non-dominated-sorting",
        "cuda",
        "gpu",
        "multi-objective-optimization",
        "pareto-optimization",
    ],
)
