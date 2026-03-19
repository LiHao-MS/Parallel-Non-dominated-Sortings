"""
Benchmark comparing HMP-NDSort and ITP-NDSort performance.

Results are saved to data/cuda/benchmark_results.json for visualization.
"""

import os
import json
import torch
import numpy as np
import argparse


def base_test(n, d, ndsort_module, warmup=5, test_iters=50):
    """
    Benchmark a single configuration.
    
    Args:
        n: Population size
        d: Number of objectives
        ndsort_module: The CUDA module to test
        warmup: Number of warmup iterations
        test_iters: Number of test iterations
    
    Returns:
        dict: Benchmark results including timing statistics
    """
    # Warmup
    dummy_pop = torch.rand((n, d), device="cuda").T.contiguous()
    for _ in range(warmup):
        _ = ndsort_module.ndsort_cuda(dummy_pop)
    torch.cuda.synchronize()

    times = []
    ranks = []

    for _ in range(test_iters):
        pop = torch.rand((n, d), device="cuda").T.contiguous()

        # CUDA Event timing
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        rank = ndsort_module.ndsort_cuda(pop)
        end_event.record()

        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))  # ms
        ranks.append(rank.max().item())

    return {
        "all_times": times,
        "avg": float(np.mean(times)),
        "median": float(np.median(times)),
        "std": float(np.std(times)),
        "all_max_ranks": ranks,
    }


def dim_test(n_list, d, ndsort_module):
    """Test multiple population sizes for a fixed number of objectives."""
    results = {}
    for n in n_list:
        print(f"    Testing N={n}...", end=" ", flush=True)
        try:
            result = base_test(n, d, ndsort_module)
            results[n] = result
            print(f"✓ ({result['avg']:.2f} ms)")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"✗ OOM")
                break
            else:
                raise
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark NDSort implementations")
    parser.add_argument("--output", "-o", default="./data/cuda/benchmark_results.json",
                        help="Output file path")
    parser.add_argument("--warmup", "-w", type=int, default=5,
                        help="Number of warmup iterations")
    parser.add_argument("--iters", "-i", type=int, default=50,
                        help="Number of test iterations")
    parser.add_argument("--quick", "-q", action="store_true",
                        help="Quick mode with fewer test cases")
    args = parser.parse_args()

    # Import modules
    try:
        import ndsort_bisplit
        import ndsort_tilewise
    except ImportError as e:
        print(f"Error: CUDA modules not available: {e}")
        print("Please build and install the package first.")
        return 1

    # Ensure output directory exists
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Test configurations
    if args.quick:
        n_values = [100, 500, 1000, 5000]
        d_values = [2, 5, 10]
    else:
        n_values = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 
                    25600, 51200, 102400, 204800]
        d_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    ndsorts = [
        ("ndsort_bisplit", ndsort_bisplit),
        ("ndsort_tilewise", ndsort_tilewise)
    ]

    print("=" * 60)
    print("NDSort Performance Benchmark")
    print("=" * 60)
    print(f"Population sizes: {n_values}")
    print(f"Objectives: {d_values}")
    print(f"Iterations: {args.iters} (warmup: {args.warmup})")
    print("=" * 60)

    results = {}

    for name, ndsort_module in ndsorts:
        print(f"\n>>> Testing: {name}")
        algo_results = {}

        for dim in d_values:
            print(f"  Dimension: {dim}")
            dim_results = dim_test(n_values, dim, ndsort_module)
            if dim_results:
                algo_results[dim] = dim_results

        results[name] = algo_results

    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n{'=' * 60}")
    print(f"Results saved to: {args.output}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
