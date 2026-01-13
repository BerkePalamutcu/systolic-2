#!/usr/bin/env python3
"""
IIR (Infinite Impulse Response) Filter with Rippling using Systolic Array Architecture
Pure Python implementation without third-party libraries

This implementation simulates a 1D systolic array for computing IIR filtering:
  y[n] = sum over k of b[k] * x[n-k] - sum over k of a[k] * y[n-k]  for k = 0 to N-1
  
Or in standard form (with a[0] = 1):
  y[n] = b[0]*x[n] + b[1]*x[n-1] + ... + b[N-1]*x[n-(N-1)]
         - a[1]*y[n-1] - a[2]*y[n-2] - ... - a[N-1]*y[n-(N-1)]

Where:
  - b[k] are the feedforward coefficients (numerator)
  - a[k] are the feedback coefficients (denominator, a[0] = 1)
  - x[n] is the input signal
  - y[n] is the output signal (with feedback)
  - N is the filter order

Architecture:
- Linear array of N processing elements (PEs)
- Each PE[k] stores coefficients b[k] and a[k]
- Input samples x[n] ripple through the array (feedforward path)
- Output samples y[n] also ripple through the array (feedback path)
- Both input and output delay lines ripple through neighbors

The "rippling" effect refers to:
1. Input data rippling through the array (feedforward path)
2. Output data rippling through the array (feedback path)
3. Data flows from left to right through neighbors
4. Each PE processes both input and output delayed values

Algorithm based on systolic array principles:
Kung, H. T., & Leiserson, C. E. (1979). Systolic arrays (for VLSI).
Sparse Matrix Proceedings, 256-282.
"""

import sys


def iir_filter_rippling(b, a, x, verbose=True):
    """
    Perform IIR filtering using systolic array with rippling.

    Args:
        b: List of feedforward coefficients [b[0], b[1], ..., b[N-1]]
        a: List of feedback coefficients [a[0]=1, a[1], ..., a[N-1]]
        x: List of input samples [x[0], x[1], ..., x[M-1]]
        verbose: whether to print step-by-step execution

    Returns:
        List of output samples y

    Algorithm:
        - N processing elements arranged linearly (PE[0] to PE[N-1])
        - Each PE[k] stores coefficients b[k] and a[k]
        - Input samples x[n] ripple through (feedforward path)
        - Output samples y[n] ripple through (feedback path)
        - At each time step:
            * New input x[n] enters PE[0] (ripples through)
            * New output y[n] is computed and also ripples through
            * Each PE[k] computes contributions from both paths
            * Results accumulate as they ripple through
    """
    N = len(b)  # Number of filter coefficients
    if len(a) != N:
        raise ValueError(f"b and a must have the same length (got {N} and {len(a)})")
    
    M = len(x)  # Number of input samples

    if verbose:
        print("\n" + "="*80)
        print("IIR FILTER WITH RIPPLING - Systolic Array Architecture")
        print("="*80)
        print(f"\nFilter order: N = {N}")
        print(f"Number of input samples: M = {M}")
        print(f"Linear array: {N} processors (PE[0] to PE[{N-1}])")
        print(f"Each PE[k] stores coefficients b[k] and a[k]")
        print(f"Input samples ripple through (feedforward path)")
        print(f"Output samples ripple through (feedback path)")
        print(f"Total time steps: {M + N - 1}")

    # Initialize output
    y = []

    # Input delay line: x_delay_line[k] stores input sample at PE[k]
    x_delay_line = [0.0] * N

    # Output delay line: y_delay_line[k] stores output sample at PE[k]
    y_delay_line = [0.0] * N

    total_steps = M + N - 1

    if verbose:
        print(f"\nFilter coefficients (stored in processors):")
        for k in range(N):
            print(f"  PE[{k}]: b[{k}] = {b[k]:.4f}, a[{k}] = {a[k]:.4f}")

    # Simulate each time step
    for t in range(total_steps):
        if verbose and t < 10:  # Show first few steps
            print(f"\n--- Step {t+1}/{total_steps} ---")
            step_operations = []

        # Determine which input sample enters at this time step
        input_n = t  # Input x[input_n] enters PE[0] at time step t

        # Create new delay line states
        x_delay_line_next = [0.0] * N
        y_delay_line_next = [0.0] * N

        # Process input rippling through the array (feedforward path)
        for k in range(N):
            if k == 0:
                # PE[0] receives new input sample
                if input_n < M:
                    new_x_input = x[input_n]
                else:
                    new_x_input = 0.0  # Zero padding after input ends
            else:
                # PE[k] receives input from PE[k-1] (rippling from left neighbor)
                new_x_input = x_delay_line[k-1]

            x_delay_line_next[k] = new_x_input

        # Compute output y[n] before updating output delay line
        # y[n] = sum(b[k]*x[n-k]) - sum(a[k]*y[n-k]) for k=0..N-1
        output_n = t

        if output_n >= 0 and output_n < M:
            # Compute feedforward part: sum(b[k]*x[n-k])
            feedforward_sum = 0.0
            ff_terms = []
            for k in range(N):
                if output_n - k >= 0:  # Only use valid past inputs
                    contribution = b[k] * x_delay_line_next[k]
                    feedforward_sum += contribution
                    if verbose and t < 10 and output_n - k < M:
                        ff_terms.append(f"b[{k}]*x[{output_n-k}]={b[k]:.2f}*{x_delay_line_next[k]:.2f}={contribution:.2f}")

            # Compute feedback part: sum(a[k]*y[n-k]) for k=1..N-1 (a[0]=1)
            feedback_sum = 0.0
            fb_terms = []
            for k in range(1, N):  # Start from k=1 (a[0] = 1)
                if output_n - k >= 0 and len(y) > output_n - k:  # Only use valid past outputs
                    contribution = a[k] * y[output_n - k]
                    feedback_sum += contribution
                    if verbose and t < 10:
                        fb_terms.append(f"a[{k}]*y[{output_n-k}]={a[k]:.2f}*{y[output_n-k]:.2f}={contribution:.2f}")

            # Compute output: y[n] = feedforward - feedback
            y_n = feedforward_sum - feedback_sum
            y.append(y_n)

            # Update output delay line (output ripples through feedback path)
            for k in range(N):
                if k == 0:
                    # PE[0] receives new output
                    new_y_input = y_n
                else:
                    # PE[k] receives output from PE[k-1] (rippling from left neighbor)
                    # Use previous output from delay line
                    if output_n - k >= 0 and len(y) > output_n - k:
                        new_y_input = y[output_n - k]
                    else:
                        new_y_input = y_delay_line[k-1] if k > 0 else 0.0

                y_delay_line_next[k] = new_y_input

            if verbose and t < 10:
                if ff_terms:
                    ff_str = " + ".join(ff_terms)
                else:
                    ff_str = "0"
                if fb_terms:
                    fb_str = " + ".join(fb_terms)
                else:
                    fb_str = "0"
                print(f"  Computing y[{output_n}]:")
                print(f"    Feedforward: {ff_str} = {feedforward_sum:.2f}")
                print(f"    Feedback: {fb_str} = {feedback_sum:.2f}")
                print(f"    y[{output_n}] = {feedforward_sum:.2f} - {feedback_sum:.2f} = {y_n:.2f}")
                print(f"  → OUTPUT y[{output_n}] = {y_n:.2f}")

        # Update delay lines for next iteration
        x_delay_line = x_delay_line_next
        y_delay_line = y_delay_line_next

        if verbose and t < 10:
            x_delay_str = " ".join(f"PE[{k}]:x[{t-k if t-k>=0 and t-k<M else '?'}]={x_delay_line[k]:.2f}" 
                                   for k in range(N) if t-k >= 0 and t-k < M)
            if x_delay_str:
                print(f"  Input delay line: {x_delay_str}")
            if len(y) > 0:
                y_delay_str = " ".join(f"PE[{k}]:y[{t-k if t-k>=0 and t-k<len(y) else '?'}]={y_delay_line[k]:.2f}" 
                                      for k in range(N) if t-k >= 0 and t-k < len(y))
                if y_delay_str:
                    print(f"  Output delay line: {y_delay_str}")

    if verbose:
        print(f"\n✓ IIR filtering complete! {len(y)} output samples produced.")

    return y


def standard_iir_filter(b, a, x):
    """
    Standard IIR filter implementation for verification.
    
    y[n] = sum(b[k]*x[n-k]) - sum(a[k]*y[n-k]) for k = 0 to N-1
    where a[0] = 1 (normalized)
    """
    N = len(b)
    M = len(x)
    y = []

    for n in range(M):
        # Feedforward part
        feedforward = 0.0
        for k in range(N):
            if n - k >= 0:
                feedforward += b[k] * x[n - k]

        # Feedback part (excluding a[0] = 1)
        feedback = 0.0
        for k in range(1, N):
            if n - k >= 0 and len(y) > n - k:
                feedback += a[k] * y[n - k]

        # Compute output
        y_n = feedforward - feedback
        y.append(y_n)

    return y


def print_signal(signal, name="Signal", max_display=20):
    """Pretty print a signal (list of samples)."""
    print(f"\n{name} ({len(signal)} samples):")
    if len(signal) <= max_display:
        print("  " + " ".join(f"{val:8.4f}" for val in signal))
    else:
        print("  " + " ".join(f"{val:8.4f}" for val in signal[:max_display]))
        print(f"  ... ({len(signal) - max_display} more samples)")


def main():
    # Parse command line arguments
    if len(sys.argv) > 1:
        filter_order = int(sys.argv[1])  # Number of filter coefficients
    else:
        filter_order = 3  # default (lower for IIR to avoid instability)

    if len(sys.argv) > 2:
        num_samples = int(sys.argv[2])  # Number of input samples
    else:
        num_samples = 8  # default

    print("\n" + "="*80)
    print("IIR FILTER WITH RIPPLING")
    print("Using 1D Systolic Array Architecture")
    print("Pure Python Implementation")
    print("="*80)

    # Generate test filter coefficients
    # Example: Simple IIR filter (low-pass filter)
    if filter_order == 3:
        # Example coefficients (normalized: a[0] = 1)
        b = [0.2, 0.3, 0.1]  # Feedforward coefficients
        a = [1.0, -0.5, 0.2]  # Feedback coefficients (a[0] = 1)
    elif filter_order == 4:
        b = [0.15, 0.25, 0.2, 0.1]
        a = [1.0, -0.4, 0.15, -0.05]
    else:
        # Generate simple coefficients
        b = [1.0 / filter_order] * filter_order
        a = [1.0] + [-0.1] * (filter_order - 1)

    # Generate test input signal
    x = [float(i+1) for i in range(num_samples)]  # Ramp function
    # Or use a step function for better visualization
    # x = [1.0 if i == 0 else 0.0 for i in range(num_samples)]

    print_signal(b, f"Feedforward Coefficients b (N={filter_order})")
    print_signal(a, f"Feedback Coefficients a (N={filter_order}, a[0]=1)")
    print_signal(x, f"Input Signal x (M={num_samples})")

    # Perform systolic IIR filtering with rippling
    y_systolic = iir_filter_rippling(b, a, x, verbose=True)

    # Verify with standard IIR filter
    y_standard = standard_iir_filter(b, a, x)

    # Display results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print_signal(y_systolic, f"Output from Systolic Array y")
    print_signal(y_standard, f"Output from Standard IIR Filter (verification)")

    # Verify correctness
    max_diff = 0
    for i in range(min(len(y_systolic), len(y_standard))):
        diff = abs(y_systolic[i] - y_standard[i])
        max_diff = max(max_diff, diff)

    if max_diff < 1e-5:
        print("\n✓ Results match! Systolic array implementation is correct.")
    else:
        print(f"\n✗ Results differ by up to {max_diff:.6f}")
        print("\nDifferences found:")
        for i in range(min(len(y_systolic), len(y_standard))):
            diff = abs(y_systolic[i] - y_standard[i])
            if diff > 1e-5:
                print(f"  y[{i}]: systolic={y_systolic[i]:.6f}, "
                      f"standard={y_standard[i]:.6f}, diff={diff:.6f}")

    # Complexity analysis
    print("\n" + "="*80)
    print("COMPLEXITY ANALYSIS")
    print("="*80)
    print(f"Time complexity: T(M, N) = O(M + N)")
    print(f"  - Processing {num_samples} input samples")
    print(f"  - Filter order: {filter_order}")
    print(f"  - Total time steps: {num_samples + filter_order - 1} = O(M + N)")
    print(f"\nNumber of processors: {filter_order} processors")
    print(f"  - Linear array with O(N) processors")
    print(f"\nCost (processors × time): C(M, N) = O(N × (M + N)) = O(N×M + N²)")
    print(f"  - Number of processors: {filter_order} = O(N)")
    print(f"  - Time steps: {num_samples + filter_order - 1} = O(M + N)")
    print(f"  - Cost: O(N) × O(M + N) = O(N×M + N²)")
    print(f"\nSequential time: T_seq = O(N×M)")
    print(f"  - Standard IIR requires O(N) operations per sample")
    print(f"  - For M samples: O(N×M) total operations")
    print(f"\nSpeedup: S(M, N) = T_seq / T_parallel ≈ O(N×M) / O(M + N)")
    print(f"  - For M >> N: Speedup ≈ O(N)")
    print(f"  - Achieves speedup through pipelining")

    print("\n" + "="*80)
    print("ALGORITHM DESCRIPTION")
    print("="*80)
    print("""
IIR Filter with Rippling using Systolic Array:

1. Architecture:
   - Linear array of N processing elements (PEs)
   - Each PE[k] stores coefficients b[k] (feedforward) and a[k] (feedback)
   - Two data paths: feedforward (input) and feedback (output)

2. Data Flow (Rippling):
   - Feedforward path: Input samples x[n] ripple through from left to right
   - Feedback path: Output samples y[n] ripple through from left to right
   - Both paths ripple through neighbors (sequential propagation)

3. Computation:
   - At time step n:
     * Input x[n] ripples through feedforward path
     * Output y[n] is computed: y[n] = sum(b[k]*x[n-k]) - sum(a[k]*y[n-k])
     * Output y[n] ripples through feedback path
   - Each PE processes both input and output delayed values

4. Feedback:
   - IIR filters have feedback: output depends on past outputs
   - Output delay line stores past outputs that ripple through
   - Creates recursive (infinite impulse response) behavior

5. Rippling Effect:
   - Input data ripples: x[n] → PE[0] → PE[1] → ... → PE[N-1]
   - Output data ripples: y[n] → PE[0] → PE[1] → ... → PE[N-1]
   - Both paths flow through neighbors (systolic behavior)
    """)

    print("\n" + "="*80)
    print("COMPARISON: IIR vs FIR")
    print("="*80)
    print("""
IIR vs FIR Filters:

1. Feedback:
   - IIR: Has feedback (output depends on past outputs)
   - FIR: No feedback (output depends only on inputs)

2. Impulse Response:
   - IIR: Infinite impulse response (theoretically infinite length)
   - FIR: Finite impulse response (length equals filter order)

3. Stability:
   - IIR: Can be unstable if poles outside unit circle
   - FIR: Always stable (no poles)

4. Computational Complexity:
   - IIR: Typically requires fewer coefficients for same performance
   - FIR: Requires more coefficients but simpler to implement

5. Systolic Implementation:
   - IIR: Requires two delay lines (input and output)
   - FIR: Requires one delay line (input only)
    """)

    print("\n" + "="*80)
    print("SYSTOLIC PROPERTIES")
    print("="*80)
    print("""
The implementation demonstrates systolic array properties:

1. Regularity: All PEs have the same structure and operation
2. Locality: Each PE only communicates with immediate neighbors
3. Pipelining: Multiple samples are processed simultaneously
4. Synchrony: All PEs operate in lockstep
5. Rippling: Data flows through neighbors in both feedforward and feedback paths
    """)


if __name__ == "__main__":
    main()
