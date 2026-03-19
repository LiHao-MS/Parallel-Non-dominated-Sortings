"""
Performance tests for non-dominated sorting algorithms.

Measures execution time for various problem sizes.
"""

import sys
import time
import torch
import argparse


def benchmark_single(n, d, ndsort_module, warmup=5, iters=10):
    """Benchmark a single configuration."""
    # Warmup
    dummy = torch.rand((n, d), device="cuda").T.contiguous()
    for _ in range(warmup):
        _ = ndsort_module.ndsort_cuda(dummy)
    torch.cuda.synchronize()
    
    # Timing
    times = []
    for _ in range(iters):
        pop = torch.rand((n, d), device="cuda").T.contiguous()
        
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        
        start_event.record()
        rank = ndsort_module.ndsort_cuda(pop)
        end_event.record()
        
        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))  # milliseconds
    
    return {
        'mean': sum(times) / len(times),
        'min': min(times),
        'max': max(times),
        'times': times
    }


def run_performance_tests():
    """Run performance tests."""
    try:
        import ndsort_bisplit
        import ndsort_tilewise
    except ImportError as e:
        print(f"CUDA modules not available: {e}")
        return False
    
    print("=" * 80)
    print("Performance Tests")
    print("=" * 80)
    print(f"{'Population':>12} | {'Obj':>3} | {'HMP (ms)':>12} | {'ITP (ms)':>12} | {'Speedup':>8}")
    print("-" * 80)
    
    test_cases = [
        (100, 2), (100, 5), (100, 10),
        (500, 2), (500, 5), (500, 10),
        (1000, 2), (1000, 5), (1000, 10),
        (5000, 2), (5000, 5), (5000, 10),
        (10000, 2), (10000, 5), (10000, 10),
    ]
    
    for n, d in test_cases:
        try:
            hmp_result = benchmark_single(n, d, ndsort_bisplit, iters=10)
            itp_result = benchmark_single(n, d, ndsort_tilewise, iters=10)
            
            speedup = hmp_result['mean'] / itp_result['mean']
            
            print(f"{n:>12} | {d:>3} | {hmp_result['mean']:>12.3f} | "
                  f"{itp_result['mean']:>12.3f} | {speedup:>8.2f}x")
        
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"{n:>12} | {d:>3} | {'OOM':>12} | {'OOM':>12} | {'N/A':>8}")
            else:
                raise
    
    print("-" * 80)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performance tests for NDSort")
    parser.add_argument("--iters", "-i", type=int, default=10, help="Number of iterations")
    args = parser.parse_args()
    
    success = run_performance_tests()
    sys.exit(0 if success else 1)
