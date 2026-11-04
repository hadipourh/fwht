"""
S-box Cryptanalysis Example using pyfwht

Demonstrates:
- Linear Approximation Table (LAT) computation for S-boxes
- Boolean component Walsh spectrum analysis
- Extracting cryptographic properties (nonlinearity, max correlation)
- GPU acceleration for large S-boxes

LAT entries are Walsh coefficients, LAT[a, b] = sum_x (-1)^(b.S(x) + a.x), so the
correlation of an approximation is LAT[a, b] / 2^m and its bias is half of that.
The `lat_max_bias` metric holds max|LAT| / 2^m, i.e. the largest |correlation|.
"""

import numpy as np
import pyfwht as fwht

# AES S-box (256-entry lookup table)
AES_SBOX = np.array([
    99, 124, 119, 123, 242, 107, 111, 197, 48, 1, 103, 43, 254, 215, 171, 118,
    202, 130, 201, 125, 250, 89, 71, 240, 173, 212, 162, 175, 156, 164, 114, 192,
    183, 253, 147, 38, 54, 63, 247, 204, 52, 165, 229, 241, 113, 216, 49, 21,
    4, 199, 35, 195, 24, 150, 5, 154, 7, 18, 128, 226, 235, 39, 178, 117,
    9, 131, 44, 26, 27, 110, 90, 160, 82, 59, 214, 179, 41, 227, 47, 132,
    83, 209, 0, 237, 32, 252, 177, 91, 106, 203, 190, 57, 74, 76, 88, 207,
    208, 239, 170, 251, 67, 77, 51, 133, 69, 249, 2, 127, 80, 60, 159, 168,
    81, 163, 64, 143, 146, 157, 56, 245, 188, 182, 218, 33, 16, 255, 243, 210,
    205, 12, 19, 236, 95, 151, 68, 23, 196, 167, 126, 61, 100, 93, 25, 115,
    96, 129, 79, 220, 34, 42, 144, 136, 70, 238, 184, 20, 222, 94, 11, 219,
    224, 50, 58, 10, 73, 6, 36, 92, 194, 211, 172, 98, 145, 149, 228, 121,
    231, 200, 55, 109, 141, 213, 78, 169, 108, 86, 244, 234, 101, 122, 174, 8,
    186, 120, 37, 46, 28, 166, 180, 198, 232, 221, 116, 31, 75, 189, 139, 138,
    112, 62, 181, 102, 72, 3, 246, 14, 97, 53, 87, 185, 134, 193, 29, 158,
    225, 248, 152, 17, 105, 217, 142, 148, 155, 30, 135, 233, 206, 85, 40, 223,
    140, 161, 137, 13, 191, 230, 66, 104, 65, 153, 45, 15, 176, 84, 187, 22
], dtype=np.uint32)


def example_basic_sbox_analysis():
    """Basic S-box analysis: component spectra and LAT metrics."""
    print("=" * 70)
    print("Example 1: Basic S-box Analysis (AES S-box)")
    print("=" * 70)
    print()

    # Analyze S-box (8x8: 8 input bits, 8 output bits)
    components, _ = fwht.sbox_analyze_components(AES_SBOX, profile_timings=True)
    lat, _ = fwht.sbox_analyze_lat(AES_SBOX, profile_timings=True)

    # Component analysis results (one component per output bit)
    print("Boolean Component Analysis:")
    print(f"  Input bits (m):        {components['m_bits']}")
    print(f"  Output bits (n):       {components['n_bits']}")
    print(f"  Table size:            {components['size']}")
    print(f"  Max |Walsh|:           {components['max_walsh']}")
    print(f"  Min nonlinearity:      {components['min_nonlinearity']}")
    print(f"  FWHT time:             {components['fwht_ms']:.3f} ms")
    print()

    # LAT analysis results
    print("Linear Approximation Table (LAT) Analysis:")
    print(f"  Max |LAT| entry:       {lat['lat_max']} (excluding trivial LAT[0,0])")
    print(f"  Max |correlation|:     {lat['lat_max_bias']:.6f}  (max|LAT| / 2^m)")
    print(f"  Max |bias|:            {lat['lat_max_bias'] / 2:.6f}  (bias = correlation / 2)")
    print(f"  Column synthesis:      {lat['column_ms']:.3f} ms")
    print(f"  Column FWHT:           {lat['fwht_ms']:.3f} ms")
    print()

    # Cryptographic interpretation
    nonlinearity = 2 ** (components['m_bits'] - 1) - lat['lat_max'] // 2
    bijective = np.unique(AES_SBOX).size == AES_SBOX.size
    print("Cryptographic Properties:")
    print(f"  Nonlinearity:          {nonlinearity} (2^(m-1) - max|LAT|/2, higher = better)")
    print(f"  Linear correlation:    {lat['lat_max_bias']:.6f} (lower = better)")
    print(f"  Linear bias:           {lat['lat_max_bias'] / 2:.6f}")
    print(f"  Bijective:             {'Yes' if bijective else 'No'}")
    print()


def example_with_spectra():
    """Retrieve full Walsh spectra for each Boolean component."""
    print("=" * 70)
    print("Example 2: Detailed Component Walsh Spectra")
    print("=" * 70)
    print()

    # Analyze with full spectra
    components, spectra = fwht.sbox_analyze_components(AES_SBOX, return_spectra=True)

    if spectra is not None:
        print(f"Spectra shape: {spectra.shape}")
        print(f"  (n_components={spectra.shape[0]}, ")
        print(f"   spectrum_size={spectra.shape[1]})")
        print()

        # Analyze each Boolean component (output bit)
        for i in range(spectra.shape[0]):
            spectrum = spectra[i]
            max_walsh = np.max(np.abs(spectrum))
            nonlinearity = (components['size'] - max_walsh) / 2

            print(f"Component {i} (output bit {i}):")
            print(f"  Max |Walsh|:       {max_walsh}")
            print(f"  Nonlinearity:      {nonlinearity}")
            print(f"  Sample coeffs:     {spectrum[:8].tolist()}")
            print()


def example_with_full_lat():
    """Retrieve and analyze the complete LAT matrix."""
    print("=" * 70)
    print("Example 3: Full LAT Matrix Analysis")
    print("=" * 70)
    print()

    # Analyze with full LAT matrix
    metrics, lat = fwht.sbox_analyze_lat(AES_SBOX, return_lat=True)

    if lat is not None:
        print(f"LAT matrix shape: {lat.shape}")
        print(f"  (input_masks={lat.shape[0]}, output_masks={lat.shape[1]})")
        print()

        # Find strongest linear approximations
        abs_lat = np.abs(lat)
        max_positions = np.argwhere(abs_lat == metrics['lat_max'])

        print(f"Found {len(max_positions)} entries with max |LAT| = {metrics['lat_max']}:")
        for input_mask, output_mask in max_positions[:5]:
            lat_value = lat[input_mask, output_mask]
            print(f"  LAT[0x{input_mask:02x}, 0x{output_mask:02x}] = {lat_value:4d} "
                  f"(correlation = {lat_value / metrics['size']:.6f})")
        if len(max_positions) > 5:
            print(f"  ... and {len(max_positions) - 5} more")
        print()

        # Distribution of LAT entries
        unique, counts = np.unique(abs_lat, return_counts=True)
        print("LAT value distribution (top 5):")
        sorted_indices = np.argsort(counts)[::-1]
        for i in sorted_indices[:5]:
            print(f"  |LAT| = {unique[i]:3d}: {counts[i]:5d} entries")
        print()


def example_gpu_accelerated():
    """Use GPU acceleration for S-box analysis (if available)."""
    print("=" * 70)
    print("Example 4: GPU-Accelerated S-box Analysis")
    print("=" * 70)
    print()

    if not fwht.has_gpu():
        print("GPU not available. Skipping GPU example.")
        print("(Build with CUDA support to enable GPU acceleration)")
        return

    print(f"GPU: {fwht.gpu.Info.get_device_name()}")
    print()

    # Analyze using GPU backend
    components, _ = fwht.sbox_analyze_components(
        AES_SBOX, backend=fwht.Backend.GPU, profile_timings=True)
    lat, _ = fwht.sbox_analyze_lat(
        AES_SBOX, backend=fwht.Backend.GPU, profile_timings=True)

    print("GPU Performance:")
    print(f"  Component FWHT:    {components['fwht_ms']:.3f} ms")
    print(f"  LAT columns:       {lat['column_ms']:.3f} ms")
    print(f"  LAT FWHT:          {lat['fwht_ms']:.3f} ms")
    total_ms = lat['column_ms'] + lat['fwht_ms']
    print(f"  Total LAT time:    {total_ms:.3f} ms")
    print()


def example_small_sbox():
    """Analyze a smaller 4-bit S-box for educational purposes."""
    print("=" * 70)
    print("Example 5: Small 4-bit S-box Analysis")
    print("=" * 70)
    print()

    # Example 4-bit S-box (PRESENT cipher S-box)
    present_sbox = np.array([
        0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
        0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2
    ], dtype=np.uint32)

    print("PRESENT S-box (4x4):")
    print(f"  Lookup table: {present_sbox.tolist()}")
    print()

    # Full analysis with spectra and LAT
    components, _ = fwht.sbox_analyze_components(present_sbox, return_spectra=True)
    metrics, lat = fwht.sbox_analyze_lat(present_sbox, return_lat=True)

    print("Analysis Results:")
    print(f"  Size:              {components['size']} (4 input bits)")
    print(f"  Max |Walsh|:       {components['max_walsh']}")
    print(f"  Nonlinearity:      {components['min_nonlinearity']}")
    print(f"  Max |LAT|:         {metrics['lat_max']} (excluding LAT[0,0])")
    print(f"  Max |correlation|: {metrics['lat_max_bias']:.6f}")
    print(f"  Max |bias|:        {metrics['lat_max_bias'] / 2:.6f}")
    print()

    # Show full LAT for small S-box (it's manageable to display)
    if lat is not None:
        print("Full LAT matrix:")
        print("     ", end="")
        for j in range(16):
            print(f"{j:4d}", end="")
        print()
        print("    " + "-" * 64)

        for i in range(16):
            print(f"{i:2d} | ", end="")
            for j in range(16):
                print(f"{lat[i, j]:4d}", end="")
            print()
        print()


def example_large_sbox_gpu():
    """Analyze a large 16-bit random S-box using GPU acceleration."""
    print("=" * 70)
    print("Example 6: Large S-box LAT Computation on GPU (16-bit)")
    print("=" * 70)
    print()

    if not fwht.has_gpu():
        print("GPU not available. Skipping large S-box example.")
        print("(This example requires CUDA-enabled GPU)")
        return

    print(f"GPU: {fwht.gpu.Info.get_device_name()}")
    print()

    # Generate random 16-bit S-box (65536 entries)
    print("Generating random 16-bit S-box (65536 entries)...")
    np.random.seed(42)
    large_sbox = np.random.permutation(65536).astype(np.uint32)
    print(f"  S-box size: {len(large_sbox)} entries")
    print(f"  Memory: {large_sbox.nbytes / 1024:.1f} KB")
    print()

    # Analyze with full LAT on GPU
    print("Computing full LAT on GPU...")
    components, _ = fwht.sbox_analyze_components(
        large_sbox, backend=fwht.Backend.GPU, profile_timings=True)
    metrics, lat = fwht.sbox_analyze_lat(
        large_sbox, backend=fwht.Backend.GPU, profile_timings=True,
        return_lat=True)        # Get full LAT matrix

    print()
    print("Results:")
    print(f"  Input/output bits:     {components['m_bits']}×{components['n_bits']}")
    print(f"  Max |Walsh|:           {components['max_walsh']}")
    print(f"  Min nonlinearity:      {components['min_nonlinearity']}")
    print()

    print("LAT Analysis:")
    print(f"  LAT shape:             {lat.shape}")
    print(f"  LAT memory:            {lat.nbytes / (1024**2):.1f} MB")
    print(f"  Max |LAT| entry:       {metrics['lat_max']} (excluding LAT[0,0])")
    print(f"  Max |correlation|:     {metrics['lat_max_bias']:.6f}")
    print(f"  Max |bias|:            {metrics['lat_max_bias'] / 2:.6f}")
    print()

    print("Performance:")
    print(f"  Component FWHT:        {components['fwht_ms']:.3f} ms")
    print(f"  LAT column synthesis:  {metrics['column_ms']:.3f} ms")
    print(f"  LAT FWHT:              {metrics['fwht_ms']:.3f} ms")
    total_ms = metrics['column_ms'] + metrics['fwht_ms']
    print(f"  Total LAT time:        {total_ms:.3f} ms")
    print()

    # Show throughput
    n_components = components['n_bits']
    n_lat_columns = lat.shape[1]
    total_transforms = n_components + n_lat_columns  # Components + LAT columns
    if total_ms > 0:
        throughput = total_transforms / (total_ms / 1000.0)
        print(f"  Throughput:            {throughput:.1f} transforms/sec")
        print(f"  ({n_components} component + {n_lat_columns} LAT column transforms)")
    print()

    # Find strongest linear approximations
    abs_lat = np.abs(lat)
    max_positions = np.argwhere(abs_lat == metrics['lat_max'])

    print(f"Strongest linear approximations ({len(max_positions)} found):")
    for input_mask, output_mask in max_positions[:3]:
        lat_value = lat[input_mask, output_mask]
        print(f"  LAT[0x{input_mask:04x}, 0x{output_mask:04x}] = {lat_value:6d} "
              f"(correlation = {lat_value / metrics['size']:.8f})")
    if len(max_positions) > 3:
        print(f"  ... and {len(max_positions) - 3} more")
    print()


def compare_backends():
    """Compare CPU vs GPU performance for S-box analysis."""
    print("=" * 70)
    print("Example 7: Backend Performance Comparison")
    print("=" * 70)
    print()

    backends = [(fwht.Backend.AUTO, 'AUTO'), (fwht.Backend.CPU, 'CPU')]
    if fwht.has_openmp():
        backends.append((fwht.Backend.OPENMP, 'OpenMP'))
    if fwht.has_gpu():
        backends.append((fwht.Backend.GPU, 'GPU'))

    print(f"Testing {len(backends)} backends with AES S-box (256 entries)...")
    print()

    for backend, label in backends:
        components, _ = fwht.sbox_analyze_components(
            AES_SBOX, backend=backend, profile_timings=True)
        lat, _ = fwht.sbox_analyze_lat(
            AES_SBOX, backend=backend, profile_timings=True)

        total = components['fwht_ms'] + lat['column_ms'] + lat['fwht_ms']

        print(f"{label:8s}: {total:7.3f} ms total")
        print(f"          Component FWHT: {components['fwht_ms']:.3f} ms")
        print(f"          LAT synthesis:  {lat['column_ms']:.3f} ms")
        print(f"          LAT FWHT:       {lat['fwht_ms']:.3f} ms")
        print()


def main():
    """Run all S-box analysis examples."""
    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "pyfwht S-box Cryptanalysis Examples" + " " * 18 + "║")
    print("╚" + "═" * 68 + "╝")
    print()

    example_basic_sbox_analysis()
    print("\n" + "─" * 70 + "\n")

    example_with_spectra()
    print("\n" + "─" * 70 + "\n")

    example_with_full_lat()
    print("\n" + "─" * 70 + "\n")

    example_gpu_accelerated()
    print("\n" + "─" * 70 + "\n")

    example_small_sbox()
    print("\n" + "─" * 70 + "\n")

    example_large_sbox_gpu()
    print("\n" + "─" * 70 + "\n")

    compare_backends()

    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()
    print("sbox_analyze_components() and sbox_analyze_lat() provide:")
    print()
    print("1. Component Analysis:")
    print("   - Walsh spectrum for each Boolean component (output bit)")
    print("   - Maximum Walsh coefficient (lower = better)")
    print("   - Nonlinearity (higher = better, measures resistance to linear attacks)")
    print()
    print("2. LAT Analysis:")
    print("   - Linear Approximation Table for all input/output mask pairs")
    print("   - Maximum |LAT| entry (excluding trivial LAT[0,0])")
    print("   - Maximum |correlation|: LAT_max / 2^m where m = input bits")
    print("   - Maximum |bias|: correlation / 2 (since correlation = 2×Pr[linear] - 1)")
    print("   - Lower bias/correlation = better resistance to linear cryptanalysis")
    print("   - Full LAT matrix (useful for finding best linear approximations)")
    print()
    print("3. Performance:")
    print("   - CPU: Single-threaded SIMD-optimized")
    print("   - OpenMP: Multi-threaded CPU parallelism")
    print("   - GPU: Massive parallelism for large S-boxes (requires CUDA)")
    print()
    print("For more information, see:")
    print("  - pyfwht documentation: https://github.com/hadipourh/fwht")
    print("  - fwht.sbox_analyze_components() and fwht.sbox_analyze_lat() docstrings")
    print("=" * 70)


if __name__ == "__main__":
    main()
