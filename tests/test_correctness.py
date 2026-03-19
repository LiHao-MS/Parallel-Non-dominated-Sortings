"""
Correctness verification tests for non-dominated sorting algorithms.

This script verifies that:
1. Both HMP-NDSort and ITP-NDSort produce consistent results
2. Results match reference implementations (e.g., EvoX)
3. Edge cases are handled correctly
"""

import sys
import torch
import argparse

def test_import_modules():
    """Test that all modules can be imported."""
    print("Testing module imports...")
    try:
        import ndsort_bisplit
        print("  ✓ ndsort_bisplit (HMP-NDSort) imported")
    except ImportError as e:
        print(f"  ✗ Failed to import ndsort_bisplit: {e}")
        return False
    
    try:
        import ndsort_tilewise
        print("  ✓ ndsort_tilewise (ITP-NDSort) imported")
    except ImportError as e:
        print(f"  ✗ Failed to import ndsort_tilewise: {e}")
        return False
    
    try:
        import ndsort_cuda
        print("  ✓ ndsort_cuda package imported")
    except ImportError as e:
        print(f"  ⚠ ndsort_cuda package import warning: {e}")
    
    return True


def test_consistency(n, d):
    """Test consistency between HMP-NDSort and ITP-NDSort."""
    try:
        import ndsort_bisplit
        import ndsort_tilewise
    except ImportError:
        print("  CUDA modules not available, skipping consistency test")
        return True
    
    pop = torch.rand((n, d), device="cuda")
    
    ranks_hmp = ndsort_bisplit.ndsort_cuda(pop.T.contiguous())
    ranks_itp = ndsort_tilewise.ndsort_cuda(pop.T.contiguous())
    
    consistent = torch.all(ranks_hmp == ranks_itp)
    
    if not consistent:
        print(f"  ✗ Inconsistency found for n={n}, d={d}")
        print(f"    HMP: {ranks_hmp[:10]}...")
        print(f"    ITP: {ranks_itp[:10]}...")
        return False
    
    return True


def test_with_reference(n, d):
    """Compare with reference implementation (EvoX if available)."""
    try:
        from evox.operators.selection.non_dominate import non_dominate_rank
        import ndsort_bisplit
    except ImportError as e:
        print(f"  Reference library not available: {e}")
        return None
    
    pop = torch.rand((n, d), device="cuda")
    
    ref_ranks = non_dominate_rank(pop)
    our_ranks = ndsort_bisplit.ndsort_cuda(pop.T.contiguous())
    
    # Compare results
    match = torch.all(ref_ranks == our_ranks)
    
    if not match:
        print(f"  ✗ Mismatch with reference for n={n}, d={d}")
        print(f"    Reference: {ref_ranks[:10]}...")
        print(f"    Ours:      {our_ranks[:10]}...")
        return False
    
    return True


def run_tests():
    """Run all correctness tests."""
    print("=" * 60)
    print("Correctness Verification Tests")
    print("=" * 60)
    
    # Test imports
    if not test_import_modules():
        print("\nModule import failed, cannot continue tests.")
        return False
    
    print()
    
    # Test parameters
    test_cases = [
        (10, 2), (100, 2), (100, 5),
        (322, 3), (1023, 4), (1024, 5),
        (1025, 6), (2048, 8), (4096, 10),
    ]
    
    # Consistency tests
    print("Running consistency tests (HMP vs ITP)...")
    all_passed = True
    for n, d in test_cases:
        result = test_consistency(n, d)
        status = "✓" if result else "✗"
        print(f"  {status} n={n:6d}, d={d:2d}")
        if not result:
            all_passed = False
    
    print()
    
    # Reference comparison tests
    print("Running reference comparison tests (vs EvoX)...")
    for n, d in test_cases[:6]:  # Fewer cases for reference test
        result = test_with_reference(n, d)
        if result is None:
            print("  ! EvoX not available, skipping reference tests")
            break
        status = "✓" if result else "✗"
        print(f"  {status} n={n:6d}, d={d:2d}")
        if result is False:
            all_passed = False
    
    print()
    print("=" * 60)
    if all_passed:
        print("All tests passed!")
    else:
        print("Some tests failed!")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test correctness of NDSort implementations")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()
    
    success = run_tests()
    sys.exit(0 if success else 1)
