#!/usr/bin/env python3
"""
FIR (Finite Impulse Response) Filter with Broadcasting using Systolic Array Architecture
Pure Python implementation without third-party libraries

This implementation simulates a 1D systolic array for computing FIR filtering:
  y[n] = sum over k of h[k] * x[n-k]  for k = 0 to N-1

Where:
  - h[k] are the filter coefficients (taps) stored in processors
  - x[n] is the input signal
  - y[n] is the output signal
  - N is the filter order (number of taps)

Architecture:
- Linear array of N processing elements (PEs)
- Each PE[k] stores one filter coefficient h[k]
- Input samples x[n] are BROADCAST to all PEs simultaneously
- Each PE maintains its own delay line (shift register)
- All PEs compute simultaneously after receiving broadcast input

The "broadcasting" effect refers to:
1. Input data is broadcast to all PEs simultaneously (fan-out pattern)
2. All PEs receive the same input at the same time
3. Each PE maintains its own delay line (shift register)
4. Data does not flow through neighbors (unlike rippling)
5. All PEs compute in parallel after receiving broadcast data

Algorithm based on systolic array principles:
Kung, H. T., & Leiserson, C. E. (1979). Systolic arrays (for VLSI).
Sparse Matrix Proceedings, 256-282.
"""

import sys


def fir_filter_broadcasting(h, x, verbose=True):
    """
    Perform FIR filtering using systolic array with broadcasting.

    Args:
        h: List of filter coefficients (taps) [h[0], h[1], ..., h[N-1]]
        x: List of input samples [x[0], x[1], ..., x[M-1]]
        verbose: whether to print step-by-step execution

    Returns:
        List of output samples y

    Algorithm:
        - N processing elements arranged linearly (PE[0] to PE[N-1])
        - Each PE[k] stores filter coefficient h[k]
        - Input samples x[n] are BROADCAST to all PEs simultaneously
        - Each PE maintains its own delay line (shift register)
        - At each time step:
            * Input x[n] is broadcast to all PEs
            * Each PE shifts its delay line and stores new input
            * All PEs compute partial products simultaneously
            * Results are accumulated (summed) to produce output
        - Output y[n] = sum of all partial products from all PEs
    """
    N = len(h)  # Number of filter taps
    M = len(x)  # Number of input samples

    if verbose:
        print("\n" + "="*80)
        print("FIR FILTER WITH BROADCASTING - Systolic Array Architecture")
        print("="*80)
        print(f"\nFilter order (number of taps): N = {N}")
        print(f"Number of input samples: M = {M}")
        print(f"Linear array: {N} processors (PE[0] to PE[{N-1}])")
        print(f"Each PE[k] stores filter coefficient h[k]")
        print(f"Input samples are BROADCAST to all PEs simultaneously")
        print(f"Each PE maintains its own delay line (shift register)")
        print(f"Total time steps: {M}")

    # Initialize output
    y = []

    # Each PE maintains its own delay line (shift register)
    # delay_lines[k] is the delay line at PE[k]
    # delay_lines[k][i] stores x[n-i] at PE[k] (i-th delay)
    delay_lines = [[0.0] * (k + 1) for k in range(N)]  # PE[k] needs k+1 delays

    # Filter coefficients stored in processors
    # PE[k] stores h[k]

    if verbose:
        print(f"\nFilter coefficients (stored in processors):")
        for k in range(N):
            print(f"  PE[{k}]: h[{k}] = {h[k]}")

    # Simulate each time step
    for t in range(M):
        if verbose and t < 10:  # Show first few steps
            print(f"\n--- Step {t+1}/{M} (Processing input x[{t}]) ---")
            step_operations = []

        # BROADCAST: Input x[t] is broadcast to all PEs simultaneously
        current_input = x[t]

        if verbose and t < 10:
            print(f"  BROADCAST: x[{t}] = {current_input:.2f} → All PEs simultaneously")

        # Process each PE
        for k in range(N):
            # PE[k] receives broadcast input
            # PE[k] maintains delay line: [x[n], x[n-1], ..., x[n-k]]
            # After shift: [x[n], x[n-1], ..., x[n-k+1]]
            # Then insert new input: [x[n+1], x[n], ..., x[n-k+1]]

            # Shift delay line (move all elements one position to the right)
            # The rightmost element is discarded
            old_delay_line = delay_lines[k][:]
            
            # Insert new input at the beginning, shift rest
            delay_lines[k][0] = current_input
            for i in range(1, len(delay_lines[k])):
                delay_lines[k][i] = old_delay_line[i-1]

            # PE[k] computes partial product: h[k] * x[n-k]
            # After shift, delay_lines[k][k] contains x[n-k]
            delayed_input = delay_lines[k][k] if k < len(delay_lines[k]) else 0.0
            partial_product = h[k] * delayed_input

            if verbose and t < 10:
                delay_str = "[" + ", ".join(f"{val:.2f}" for val in delay_lines[k]) + "]"
                operation = (
                    f"PE[{k}]: received broadcast x[{t}]={current_input:.2f}, "
                    f"delay_line={delay_str}, "
                    f"using delayed_input=x[{t-k}]={delayed_input:.2f}, "
                    f"computed h[{k}]*x[{t-k}] = {h[k]}*{delayed_input:.2f} = {partial_product:.2f}"
                )
                step_operations.append(operation)

        # Compute output y[n] by summing all partial products
        # y[n] = sum over k of h[k] * x[n-k]
        y_n = 0.0
        terms = []
        for k in range(N):
            if t - k >= 0:  # Only use valid past inputs
                delayed_input = delay_lines[k][k] if k < len(delay_lines[k]) else 0.0
                contribution = h[k] * delayed_input
                y_n += contribution
                if verbose and t < 10:
                    terms.append(f"h[{k}]*x[{t-k}]={h[k]}*{delayed_input:.2f}={contribution:.2f}")

        y.append(y_n)
        if verbose and t < 10:
            if terms:
                print(f"\n  Computing y[{t}] = " + " + ".join(terms) + f" = {y_n:.2f}")
            print(f"  → OUTPUT y[{t}] = {y_n:.2f}")

        if verbose and t < 10 and step_operations:
            for op in step_operations:
                print(f"  {op}")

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
    print("FIR FILTER WITH BROADCASTING")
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

    # Perform systolic FIR filtering with broadcasting
    y_systolic = fir_filter_broadcasting(h, x, verbose=True)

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
    print(f"Time complexity: T(M, N) = O(M)")
    print(f"  - Processing {num_samples} input samples")
    print(f"  - Filter order: {filter_order} taps")
    print(f"  - Total time steps: {num_samples} = O(M)")
    print(f"  - Each step: O(N) operations (all PEs compute in parallel)")
    print(f"\nNumber of processors: {filter_order} processors")
    print(f"  - Linear array with O(N) processors")
    print(f"\nCost (processors × time): C(M, N) = O(N × M) = O(N×M)")
    print(f"  - Number of processors: {filter_order} = O(N)")
    print(f"  - Time steps: {num_samples} = O(M)")
    print(f"  - Cost: O(N) × O(M) = O(N×M)")
    print(f"\nSequential time: T_seq = O(N×M)")
    print(f"  - Standard FIR requires O(N) operations per sample")
    print(f"  - For M samples: O(N×M) total operations")
    print(f"\nSpeedup: S(M, N) = T_seq / T_parallel = O(N×M) / O(M) = O(N)")
    print(f"  - Achieves linear speedup through parallel computation")
    print(f"  - All PEs compute simultaneously after broadcast")

    print("\n" + "="*80)
    print("ALGORITHM DESCRIPTION")
    print("="*80)
    print("""
FIR Filter with Broadcasting using Systolic Array:

1. Architecture:
   - Linear array of N processing elements (PEs)
   - Each PE[k] stores one filter coefficient h[k]
   - Input samples are broadcast to all PEs simultaneously

2. Data Flow (Broadcasting):
   - Input samples x[n] are BROADCAST to all PEs at the same time
   - All PEs receive the same input simultaneously (fan-out pattern)
   - No sequential propagation: data does not flow through neighbors
   - Each PE maintains its own delay line (shift register)

3. Computation:
   - At each time step n:
     * Input x[n] is broadcast to all PEs
     * Each PE[k] shifts its delay line and stores x[n]
     * Each PE[k] uses x[n-k] from its delay line
     * All PEs compute h[k] * x[n-k] simultaneously
   - Output y[n] = sum over k of h[k] * x[n-k]
   - Output is computed by summing contributions from all PEs

4. Output:
   - Output y[n] is computed at time step n
   - All partial products computed in parallel

5. Broadcasting Effect:
   - Input data is broadcast: x[n] → All PEs simultaneously
   - No neighbor-to-neighbor communication for input distribution
   - All PEs receive data at the same time
   - Parallel computation: all PEs work simultaneously
    """)

    print("\n" + "="*80)
    print("COMPARISON: BROADCASTING vs RIPPLING")
    print("="*80)
    print("""
Broadcasting vs Rippling:

1. Data Distribution:
   - BROADCASTING: Input data is sent to all PEs simultaneously
   - RIPPLING: Input data flows sequentially through neighbors

2. Communication Pattern:
   - BROADCASTING: Fan-out pattern (one-to-many)
   - RIPPLING: Sequential pattern (one-to-one, neighbor-to-neighbor)

3. Delay Line:
   - BROADCASTING: Each PE maintains its own independent delay line
   - RIPPLING: Delay line is formed by data flowing through PEs

4. Timing:
   - BROADCASTING: All PEs receive input at the same time step
   - RIPPLING: PEs receive input at different time steps (sequential)

5. Complexity:
   - BROADCASTING: O(M) time steps (one per input sample)
   - RIPPLING: O(M + N) time steps (includes propagation time)

6. Hardware Requirements:
   - BROADCASTING: Requires broadcast network (fan-out)
   - RIPPLING: Requires simple neighbor connections only
    """)

    print("\n" + "="*80)
    print("SYSTOLIC PROPERTIES")
    print("="*80)
    print("""
The implementation demonstrates systolic array properties:

1. Regularity: All PEs have the same structure and operation
2. Parallelism: All PEs compute simultaneously after broadcast
3. Synchrony: All PEs operate in lockstep
4. Broadcasting: Data is distributed to all PEs simultaneously
5. Locality: Each PE maintains its own delay line (local storage)
    """)


if __name__ == "__main__":
    main()
