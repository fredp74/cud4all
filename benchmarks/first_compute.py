
import time
import numpy as np
import pyopencl as cl

print("=" * 50)
print("Cud4All - First Compute v0.0.1")
print("Your GPU. Your Data. Your Freedom.")
print("=" * 50)

# GPU detection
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
print(f"Vendor: {device.vendor}")
print(f"OpenCL global memory: {device.global_mem_size / 1024**3:.2f} GiB")

# Generate data
n = 10_000_000
rng = np.random.default_rng(42)

a = rng.random(n, dtype=np.float32)
b = rng.random(n, dtype=np.float32)
result = np.empty_like(a)

# OpenCL kernel
program = cl.Program(ctx, """
__kernel void vector_add(
    __global const float *a,
    __global const float *b,
    __global float *c)
{
    size_t i = get_global_id(0);
    c[i] = a[i] + b[i];
}
""").build()

kernel = program.vector_add
mf = cl.mem_flags

a_buf = cl.Buffer(ctx, mf.READ_ONLY, a.nbytes)
b_buf = cl.Buffer(ctx, mf.READ_ONLY, b.nbytes)
c_buf = cl.Buffer(ctx, mf.WRITE_ONLY, result.nbytes)

# Warm-up
cl.enqueue_copy(queue, a_buf, a)
cl.enqueue_copy(queue, b_buf, b)
kernel(queue, (n,), None, a_buf, b_buf, c_buf)
cl.enqueue_copy(queue, result, c_buf).wait()

cpu_times = []
gpu_times = []
total_times = []

# Benchmark: 10 iterations
for _ in range(10):
    start = time.perf_counter()
    expected = a + b
    cpu_times.append(time.perf_counter() - start)

    start = time.perf_counter()

    cl.enqueue_copy(queue, a_buf, a)
    cl.enqueue_copy(queue, b_buf, b)

    event = kernel(
        queue, (n,), None,
        a_buf, b_buf, c_buf
    )

    cl.enqueue_copy(queue, result, c_buf).wait()

    total_times.append(time.perf_counter() - start)
    gpu_times.append(
        (event.profile.end - event.profile.start) * 1e-9
    )

cpu = float(np.median(cpu_times))
gpu = float(np.median(gpu_times))
total = float(np.median(total_times))

valid = np.allclose(expected, result, rtol=1e-6, atol=1e-7)
error = np.max(np.abs(expected - result))

print("\n--- BENCHMARK RESULTS ---")
print(f"Elements: {n:,}")
print("Precision: FP32")
print(f"Data size: {3 * a.nbytes / 1e6:.2f} MB")
print(f"CPU NumPy: {cpu * 1000:.3f} ms")
print(f"GPU kernel: {gpu * 1000:.3f} ms")
print(f"GPU with transfers: {total * 1000:.3f} ms")
print(f"Kernel speedup: {cpu / gpu:.2f}x")
print(f"End-to-end speedup: {cpu / total:.2f}x")
print(f"GPU bandwidth: {3 * a.nbytes / gpu / 1e9:.2f} GB/s")
print(f"Maximum error: {error}")
print(f"Validation: {'PASS' if valid else 'FAIL'}")

if not valid:
    raise SystemExit(1)

print("\nCud4All First Compute: SUCCESS")
