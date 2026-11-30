
import time
import numpy as np
import pyopencl as cl

print("=" * 60)
print("Cud4All - Ignition GEMM Benchmark")
print("FP32 Matrix Multiplication")
print("=" * 60)

devices = [
    d for p in cl.get_platforms()
    for d in p.get_devices()
    if d.type & cl.device_type.GPU
]

if not devices:
    raise RuntimeError("No OpenCL GPU detected")

device = devices[0]
ctx = cl.Context([device])

queue = cl.CommandQueue(
    ctx,
    properties=cl.command_queue_properties.PROFILING_ENABLE
)

print(f"GPU: {device.name}")
print(f"NumPy: {np.__version__}")
print(f"PyOpenCL: {cl.VERSION_TEXT}")

TILE = 16
REPEATS = 5
SIZES = [512, 1024, 2048]

if (
    device.max_work_group_size < TILE * TILE
    or device.max_work_item_sizes[0] < TILE
    or device.max_work_item_sizes[1] < TILE
    or device.local_mem_size < 2 * TILE * TILE * 4
):
    raise RuntimeError("GPU does not support the selected tile")

source = """
#define TILE 16

__kernel void gemm_naive(
    __global const float *A,
    __global const float *B,
    __global float *C,
    const int N)
{
    int col = get_global_id(0);
    int row = get_global_id(1);

    float sum = 0.0f;

    for (int k = 0; k < N; k++)
        sum += A[row * N + k] * B[k * N + col];

    C[row * N + col] = sum;
}

__kernel void gemm_tiled(
    __global const float *A,
    __global const float *B,
    __global float *C,
    const int N)
{
    int col = get_global_id(0);
    int row = get_global_id(1);

    int lx = get_local_id(0);
    int ly = get_local_id(1);

    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    float sum = 0.0f;

    for (int t = 0; t < N / TILE; t++)
    {
        As[ly][lx] = A[row * N + t * TILE + lx];
        Bs[ly][lx] = B[(t * TILE + ly) * N + col];

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TILE; k++)
            sum += As[ly][k] * Bs[k][lx];

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    C[row * N + col] = sum;
}
"""

program = cl.Program(ctx, source).build()

naive = program.gemm_naive
tiled = program.gemm_tiled

mf = cl.mem_flags
rng = np.random.default_rng(42)


def benchmark_gpu(kernel, local_size, n,
                  a, b, result, expected,
                  a_buf, b_buf, c_buf):

    kernel_times = []
    total_times = []
    max_error = 0.0

    # Warm-up
    cl.enqueue_copy(queue, a_buf, a)
    cl.enqueue_copy(queue, b_buf, b)

    kernel(
        queue, (n, n), local_size,
        a_buf, b_buf, c_buf, np.int32(n)
    )

    queue.finish()

    for _ in range(REPEATS):

        start = time.perf_counter()

        cl.enqueue_copy(queue, a_buf, a)
        cl.enqueue_copy(queue, b_buf, b)

        event = kernel(
            queue, (n, n), local_size,
            a_buf, b_buf, c_buf, np.int32(n)
        )

        cl.enqueue_copy(queue, result, c_buf).wait()

        total_times.append(
            time.perf_counter() - start
        )

        kernel_times.append(
            (event.profile.end - event.profile.start)
            * 1e-9
        )

        np.testing.assert_allclose(
            result, expected,
            rtol=2e-5, atol=1e-4
        )

        max_error = max(
            max_error,
            float(np.max(np.abs(expected - result)))
        )

    return (
        float(np.median(kernel_times)),
        float(np.median(total_times)),
        max_error
    )


for n in SIZES:

    assert n % TILE == 0

    print("\n" + "-" * 60)
    print(f"Matrix size: {n} x {n}")
    print("-" * 60)

    a = rng.random((n, n), dtype=np.float32)
    b = rng.random((n, n), dtype=np.float32)

    expected = np.empty_like(a)
    result = np.empty_like(a)

    a_buf = cl.Buffer(ctx, mf.READ_ONLY, a.nbytes)
    b_buf = cl.Buffer(ctx, mf.READ_ONLY, b.nbytes)
    c_buf = cl.Buffer(ctx, mf.WRITE_ONLY, result.nbytes)

    # CPU warm-up
    np.matmul(a, b, out=expected)

    cpu_times = []

    for _ in range(REPEATS):

        start = time.perf_counter()

        np.matmul(a, b, out=expected)

        cpu_times.append(
            time.perf_counter() - start
        )

    cpu = float(np.median(cpu_times))

    nk, nt, ne = benchmark_gpu(
        naive, None, n,
        a, b, result, expected,
        a_buf, b_buf, c_buf
    )

    tk, tt, te = benchmark_gpu(
        tiled, (TILE, TILE), n,
        a, b, result, expected,
        a_buf, b_buf, c_buf
    )

    flops = 2.0 * n ** 3

    print(f"CPU NumPy:          {cpu * 1000:.3f} ms")
    print(f"CPU throughput:     {flops / cpu / 1e9:.2f} GFLOP/s")

    print("\nOpenCL Naive:")
    print(f"  Kernel:           {nk * 1000:.3f} ms")
    print(f"  With transfers:   {nt * 1000:.3f} ms")
    print(f"  Throughput:       {flops / nk / 1e9:.2f} GFLOP/s")
    print(f"  Kernel speedup:   {cpu / nk:.2f}x")
    print(f"  Total speedup:    {cpu / nt:.2f}x")
    print(f"  Maximum error:    {ne:.8f}")

    print("\nOpenCL Tiled:")
    print(f"  Kernel:           {tk * 1000:.3f} ms")
    print(f"  With transfers:   {tt * 1000:.3f} ms")
    print(f"  Throughput:       {flops / tk / 1e9:.2f} GFLOP/s")
    print(f"  Kernel speedup:   {cpu / tk:.2f}x")
    print(f"  Total speedup:    {cpu / tt:.2f}x")
    print(f"  Maximum error:    {te:.8f}")

    print(f"\nTiled vs Naive:     {nk / tk:.2f}x")
    print("Validation: PASS")

    a_buf.release()
    b_buf.release()
    c_buf.release()

print("\nCud4All Ignition GEMM: SUCCESS")
