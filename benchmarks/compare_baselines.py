"""
Benchmark comparison with baseline implementations (EvoX, Pymoo).

Tests our implementations against existing libraries for reference.
"""

import os
import json
import time
import torch
import numpy as np
import argparse


def evox_test(n, d, warmup=5, test_iters=50):
    """Benchmark EvoX GPU implementation."""
    try:
        from evox.operators.selection.non_dominate import non_dominate_rank
    except ImportError:
        print("  Warning: EvoX not available")
        return None

    # Warmup
    dummy_pop = torch.rand((n, d), device="cuda")
    for _ in range(warmup):
        _ = non_dominate_rank(dummy_pop)
    torch.cuda.synchronize()

    times = []
    ranks = []

    for _ in range(test_iters):
        pop = torch.rand((n, d), device="cuda")

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        rank = non_dominate_rank(pop)
        end_event.record()

        torch.cuda.synchronize()
        times.append(start_event.elapsed_time(end_event))
        ranks.append(rank.max().item())

    return {
        "all_times": times,
        "avg": float(np.mean(times)),
        "median": float(np.median(times)),
        "std": float(np.std(times)),
        "max_rank": float(np.mean(ranks)),
    }


def pymoo_test(n, d, warmup=5, test_iters=50):
    """Benchmark Pymoo CPU implementation."""
    try:
        from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    except ImportError:
        print("  Warning: Pymoo not available")
        return None

    # Warmup
    dummy_pop = np.random.rand(n, d)
    for _ in range(warmup):
        NonDominatedSorting().do(dummy_pop)

    times = []
    ranks = []

    for _ in range(test_iters):
        pop = np.random.rand(n, d)

        start_t = time.perf_counter()
        fronts = NonDominatedSorting().do(pop)
        end_t = time.perf_counter()

        elapsed_ms = (end_t - start_t) * 1000
        times.append(elapsed_ms)
        ranks.append(len(fronts) - 1)

    return {
        "all_times": times,
        "avg": float(np.mean(times)),
        "median": float(np.median(times)),
        "std": float(np.std(times)),
        "max_rank": float(np.mean(ranks)),
    }


def run_dim_test(n_list, d, test_func, framework_name):
    """Run tests for multiple population sizes."""
    results = {}
    print(f"  Testing {framework_name} | D={d}")

    for pop_size in n_list:
        print(f"    N={pop_size}...", end=" ", flush=True)

        try:
            result = test_func(pop_size, d)
            if result:
                results[pop_size] = result
                print(f"✓ ({result['avg']:.2f} ms)")
        except torch.cuda.OutOfMemoryError:
            print("✗ OOM")
            break
        except MemoryError:
            print("✗ Memory Error")
            break
        except Exception as e:
            print(f"✗ Error: {e}")
            break

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark against baseline implementations"
    )
    parser.add_argument("--output", "-o", 
                        default="./data/cuda/nds_benchmark.json",
                        help="Output file path")
    parser.add_argument("--quick", "-q", action="store_true",
                        help="Quick mode with fewer test cases")
    args = parser.parse_args()

    # Ensure output directory exists
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Test configurations
    if args.quick:
        n_values = [100, 500, 1000, 5000]
        d_values = [2, 5, 10]
    else:
        n_values = [50, 100, 200, 400, 800, 1600, 3200, 6400, 
                    12800, 25600, 51200]
        d_values = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    benchmarks = {
        "evox_cuda": evox_test,
        "pymoo_cpu": pymoo_test,
    }

    print("=" * 60)
    print("Baseline Comparison Benchmark")
    print("=" * 60)
    print(f"Population sizes: {n_values}")
    print(f"Objectives: {d_values}")
    print("=" * 60)

    final_results = {}

    for name, func in benchmarks.items():
        print(f"\n>>> Algorithm: {name}")
        algo_results = {}

        for dim in d_values:
            dim_results = run_dim_test(n_values, dim, func, name)
            if dim_results:
                algo_results[dim] = dim_results

        if algo_results:
            final_results[name] = algo_results

    # Save results
    with open(args.output, "w") as f:
        json.dump(final_results, f, indent=4)

    print(f"\n{'=' * 60}")
    print(f"Results saved to: {args.output}")

    # Print summary
    target_n = 2000
    print(f"\nSummary (N={target_n}):")
    for name, res in final_results.items():
        print(f"  [{name}]")
        for d in d_values:
            if d in res and target_n in res[d]:
                t = res[d][target_n]["avg"]
                print(f"    D={d:2d}: {t:.4f} ms")

    print("=" * 60)

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
