#!/usr/bin/env python3
"""
FIR (Finite Impulse Response) Filter with Rippling using Systolic Array Architecture
Pure Python implementation without third-party libraries

This implementation simulates a 1D systolic array for computing FIR filtering:
  y[n] = sum over k of h[k] * x[n-k]  for k = 0 to N-1

Where:
  - h[k] are the filter coefficients (taps) stored in processors
  - x[n] is the input signal flowing through the array
  - y[n] is the output signal
  - N is the filter order (number of taps)

Architecture:
- Linear array of N processing elements (PEs)
- Each PE[k] stores one filter coefficient h[k]
- Input samples x[n] flow through the array (rippling effect)
- Each PE stores a delayed version of the input (tapped delay line)
- Results ripple through the array and are accumulated

The "rippling" effect refers to:
1. Input data rippling through the array (each PE receives it with delays)
2. Each PE maintains a delay line of past input samples
3. Data flows from left to right through neighbors

Algorithm based on systolic array principles:
Kung, H. T., & Leiserson, C. E. (1979). Systolic arrays (for VLSI).
Sparse Matrix Proceedings, 256-282.
"""

import sys


def fir_filter_rippling(h, x, verbose=True):
    """
    Perform FIR filtering using systolic array with rippling.

    Args:
        h: List of filter coefficients (taps) [h[0], h[1], ..., h[N-1]]
        x: List of input samples [x[0], x[1], ..., x[M-1]]
        verbose: whether to print step-by-step execution

    Returns:
        List of output samples y

    Algorithm:
        - N processing elements arranged linearly (PE[0] to PE[N-1])
        - Each PE[k] stores filter coefficient h[k]
        - Input samples x[n] enter from the left and ripple through
        - Each PE maintains a delay register (stores one input sample)
        - At each time step:
            * New input enters PE[0]
            * Each PE[k] receives input from PE[k-1] (rippling)
            * PE[k] computes: partial = h[k] * delayed_input
            * Partial results accumulate and ripple to the right
        - Output y[n] = sum of all partial products
    """
    N = len(h)  # Number of filter taps
    M = len(x)  # Number of input samples

    if verbose:
        print("\n" + "="*80)
        print("FIR FILTER WITH RIPPLING - Systolic Array Architecture")
        print("="*80)
        print(f"\nFilter order (number of taps): N = {N}")
        print(f"Number of input samples: M = {M}")
        print(f"Linear array: {N} processors (PE[0] to PE[{N-1}])")
        print(f"Each PE[k] stores filter coefficient h[k]")
        print(f"Input samples ripple through the array from left to right")
        print(f"Total time steps: {M + N - 1}")

    # Initialize output
    y = []

    # Delay line: delay_line[k] stores the input sample currently at PE[k]
    # This implements the tapped delay line (rippling of input data)
    delay_line = [0.0] * N

    # Filter coefficients stored in processors
    # PE[k] stores h[k]

    total_steps = M + N - 1

    if verbose:
        print(f"\nFilter coefficients (stored in processors):")
        for k in range(N):
            print(f"  PE[{k}]: h[{k}] = {h[k]}")

    # Simulate each time step
    for t in range(total_steps):
        if verbose and t < 10:  # Show first few steps
            print(f"\n--- Step {t+1}/{total_steps} ---")
            step_operations = []

        # Determine which input sample enters at this time step
        input_n = t  # Input x[input_n] enters PE[0] at time step t

        # Create new delay line state
        delay_line_next = [0.0] * N

        # Process input rippling through the array
        for k in range(N):
            if k == 0:
                # PE[0] receives new input sample
                if input_n < M:
                    new_input = x[input_n]
                else:
                    new_input = 0.0  # Zero padding after input ends
            else:
                # PE[k] receives input from PE[k-1] (rippling from left neighbor)
                new_input = delay_line[k-1]

            # Update delay line (input ripples through)
            delay_line_next[k] = new_input

        # Compute output y[n] at time step t
        # At time step n, the delay line contains:
        #   delay_line[0] = x[n]   (just entered)
        #   delay_line[1] = x[n-1] (entered at n-1, rippled to PE[1])
        #   delay_line[2] = x[n-2]
        #   delay_line[3] = x[n-3]
        # So y[n] = sum of h[k] * delay_line[k] for k=0..N-1
        
        output_n = t  # Compute y[output_n] at time step t
        
        if output_n >= 0 and output_n < M:
            # Compute output by summing contributions from all PEs
            y_n = 0.0
            terms = []
            for k in range(N):
                if output_n - k >= 0:  # Only use valid past inputs
                    contribution = h[k] * delay_line_next[k]
                    y_n += contribution
                    if verbose and t < 10 and output_n - k < M:
                        terms.append(f"h[{k}]*x[{output_n-k}]={h[k]}*{delay_line_next[k]:.2f}={contribution:.2f}")
            
            y.append(y_n)
            if verbose and t < 10:
                if terms:
                    print(f"  Computing y[{output_n}] = " + " + ".join(terms) + f" = {y_n:.2f}")
                print(f"  → OUTPUT y[{output_n}] = {y_n:.2f}")

        # Update delay line for next iteration
        delay_line = delay_line_next

        if verbose and t < 10:
            delay_str = " ".join(f"PE[{k}]:x[{t-k if t-k>=0 and t-k<M else '?'}]={delay_line[k]:.2f}" 
                                for k in range(N) if t-k >= 0 and t-k < M)
            if delay_str:
                print(f"  Delay line state: {delay_str}")

    if verbose:
        print(f"\n✓ FIR filtering complete! {len(y)} output samples produced.")

    return y


def standard_fir_filter(h, x):
    """
    Standard FIR filter implementation for verification.
    
    y[n] = sum over k of h[k] * x[n-k]  for k = 0 to N-1
    """
    N = len(h)
    M = len(x)
    y = []

    for n in range(M):
        y_n = 0
        for k in range(N):
            if n - k >= 0:
                y_n += h[k] * x[n - k]
        y.append(y_n)

    return y


def print_signal(signal, name="Signal", max_display=20):
    """Pretty print a signal (list of samples)."""
    print(f"\n{name} ({len(signal)} samples):")
    if len(signal) <= max_display:
        print("  " + " ".join(f"{val:6.2f}" for val in signal))
    else:
        print("  " + " ".join(f"{val:6.2f}" for val in signal[:max_display]))
        print(f"  ... ({len(signal) - max_display} more samples)")


def main():
    # Parse command line arguments
    if len(sys.argv) > 1:
        filter_order = int(sys.argv[1])  # Number of filter taps
    else:
        filter_order = 4  # default

    if len(sys.argv) > 2:
        num_samples = int(sys.argv[2])  # Number of input samples
    else:
        num_samples = 8  # default

    print("\n" + "="*80)
    print("FIR FILTER WITH RIPPLING")
    print("Using 1D Systolic Array Architecture")
    print("Pure Python Implementation")
    print("="*80)

    # Generate test filter coefficients
    if filter_order == 4:
        h = [0.25, 0.5, 0.25, 0.1]  # Example coefficients
    else:
        h = [1.0 / filter_order] * filter_order

    # Generate test input signal
    x = [float(i+1) for i in range(num_samples)]  # Ramp function

    print_signal(h, f"Filter Coefficients h (N={filter_order})")
    print_signal(x, f"Input Signal x (M={num_samples})")

    # Perform systolic FIR filtering with rippling
    y_systolic = fir_filter_rippling(h, x, verbose=True)

    # Verify with standard FIR filter
    y_standard = standard_fir_filter(h, x)

    # Display results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print_signal(y_systolic, f"Output from Systolic Array y")
    print_signal(y_standard, f"Output from Standard FIR Filter (verification)")

    # Verify correctness
    max_diff = 0
    for i in range(min(len(y_systolic), len(y_standard))):
        diff = abs(y_systolic[i] - y_standard[i])
        max_diff = max(max_diff, diff)

    if max_diff < 1e-6:
        print("\n✓ Results match! Systolic array implementation is correct.")
    else:
        print(f"\n✗ Results differ by up to {max_diff:.6f}")
        print("\nDifferences found:")
        for i in range(min(len(y_systolic), len(y_standard))):
            diff = abs(y_systolic[i] - y_standard[i])
            if diff > 1e-6:
                print(f"  y[{i}]: systolic={y_systolic[i]:.6f}, "
                      f"standard={y_standard[i]:.6f}, diff={diff:.6f}")

    # Complexity analysis
    print("\n" + "="*80)
    print("COMPLEXITY ANALYSIS")
    print("="*80)
    print(f"Time complexity: T(M, N) = O(M + N)")
    print(f"  - Processing {num_samples} input samples")
    print(f"  - Filter order: {filter_order} taps")
    print(f"  - Total time steps: {num_samples + filter_order - 1} = O(M + N)")
    print(f"\nNumber of processors: {filter_order} processors")
    print(f"  - Linear array with O(N) processors")
    print(f"\nCost (processors × time): C(M, N) = O(N × (M + N)) = O(N×M + N²)")
    print(f"  - Number of processors: {filter_order} = O(N)")
    print(f"  - Time steps: {num_samples + filter_order - 1} = O(M + N)")
    print(f"  - Cost: O(N) × O(M + N) = O(N×M + N²)")
    print(f"\nSequential time: T_seq = O(N×M)")
    print(f"  - Standard FIR requires O(N) operations per sample")
    print(f"  - For M samples: O(N×M) total operations")
    print(f"\nSpeedup: S(M, N) = T_seq / T_parallel ≈ O(N×M) / O(M + N)")
    print(f"  - For M >> N: Speedup ≈ O(N)")
    print(f"  - Achieves speedup through pipelining and parallelism")

    print("\n" + "="*80)
    print("ALGORITHM DESCRIPTION")
    print("="*80)
    print("""
FIR Filter with Rippling using Systolic Array:

1. Architecture:
   - Linear array of N processing elements (PEs)
   - Each PE[k] stores one filter coefficient h[k]
   - Input samples flow through the array (rippling effect)

2. Data Flow (Rippling):
   - Input samples x[n] enter from the left (PE[0])
   - Each sample ripples through all PEs from left to right
   - PE[k] receives input from PE[k-1] with one time step delay
   - This creates a tapped delay line (rippling effect)
   - Each PE maintains one delay register

3. Computation:
   - At time step n, PE[k] has delayed input x[n-k] (rippled from left)
   - Each PE[k] computes: partial = h[k] * delayed_input
   - Output y[n] = sum over k of h[k] * x[n-k]
   - Output is computed by summing contributions from all PEs

4. Output:
   - Output y[n] is computed at time step n
   - Requires all delayed inputs to be available in the delay line

5. Rippling Effect:
   - Input data ripples: x[n] → PE[0] → PE[1] → ... → PE[N-1]
   - Each PE stores one sample, creating a delay line
   - Data flows through neighbors (systolic behavior)
   - No direct array access: all communication through neighbors
    """)

    print("\n" + "="*80)
    print("SYSTOLIC PROPERTIES")
    print("="*80)
    print("""
The implementation demonstrates key systolic array properties:

1. Regularity: All PEs have the same structure and operation
2. Locality: Each PE only communicates with immediate neighbors
3. Pipelining: Multiple input samples are processed simultaneously
4. Synchrony: All PEs operate in lockstep
5. Rippling: Data flows through neighbors creating a ripple effect
    """)


if __name__ == "__main__":
    main()
