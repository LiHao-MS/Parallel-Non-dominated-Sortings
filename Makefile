# Makefile for NDSort-CUDA
.PHONY: help install install-dev test benchmark clean format

PYTHON := python
PIP := pip

help:
	@echo "Available targets:"
	@echo "  install      - Install the package"
	@echo "  install-dev  - Install with development dependencies"
	@echo "  test         - Run correctness tests"
	@echo "  benchmark    - Run performance benchmarks"
	@echo "  clean        - Clean build artifacts"
	@echo "  format       - Format Python code with black"

# Installation
install:
	$(PIP) install . --no-build-isolation

install-dev:
	$(PIP) install -e ".[dev,benchmark]" --no-build-isolation

install-benchmark:
	$(PIP) install -e ".[benchmark]" --no-build-isolation

# Testing
test:
	$(PYTHON) -m pytest tests/ -v

test-correctness:
	$(PYTHON) tests/test_correctness.py

test-performance:
	$(PYTHON) tests/test_performance.py

# Benchmarking
benchmark:
	$(PYTHON) benchmarks/compare_versions.py

benchmark-baselines:
	$(PYTHON) benchmarks/compare_baselines.py

# Visualization
plot-speedup:
	$(PYTHON) scripts/visualization/plot_speedup.py

plot-logtime:
	$(PYTHON) scripts/visualization/plot_logtime.py

# Cleaning
clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf __pycache__/
	rm -rf ndsort_cuda/__pycache__/
	rm -rf tests/__pycache__/
	rm -rf benchmarks/__pycache__/
	rm -rf scripts/__pycache__/
	find . -name "*.so" -delete
	find . -name "*.pyc" -delete
	find . -name "*.pyo" -delete
	rm -rf .pytest_cache/
	rm -rf data/

# Code formatting
format:
	$(PYTHON) -m black ndsort_cuda/ tests/ benchmarks/ scripts/

# Check formatting
check-format:
	$(PYTHON) -m black --check ndsort_cuda/ tests/ benchmarks/ scripts/
