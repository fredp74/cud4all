
import time
import numpy as np
import pyopencl as cl

print("=" * 55)
print("Cud4All - Ignition Experimental Benchmark")
print("Persistent GPU Memory")
print("=" * 55)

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

n = 10_000_000
iterations = 100
repeats = 5

rng = np.random.default_rng(42)
a = rng.random(n, dtype=np.float32)
b = rng.random(n, dtype=np.float32)

result = np.empty_like(a)
expected = np.empty_like(a)

print(f"GPU: {device.name}")
print(f"Elements: {n:,}")
print(f"Iterations: {iterations}")
print(f"Total additions: {n * iterations:,}")

program = cl.Program(ctx, """
__kernel void accumulate(
    __global float *a,
    __global const float *b)
{
    size_t i = get_global_id(0);
    a[i] = a[i] + b[i];
}
""").build()

kernel = program.accumulate
mf = cl.mem_flags

a_buf = cl.Buffer(ctx, mf.READ_WRITE, a.nbytes)
b_buf = cl.Buffer(ctx, mf.READ_ONLY, b.nbytes)

# Warm-up GPU
cl.enqueue_copy(queue, a_buf, a)
cl.enqueue_copy(queue, b_buf, b)
kernel(queue, (n,), None, a_buf, b_buf)
queue.finish()

# Warm-up CPU
np.add(a, b, out=expected)

cpu_times = []
gpu_times = []
total_times = []

for _ in range(repeats):

    # CPU reference with reusable memory
    start = time.perf_counter()

    np.copyto(expected, a)

    for i in range(iterations):
        np.add(expected, b, out=expected)

    cpu_times.append(time.perf_counter() - start)

    # GPU with persistent memory
    start = time.perf_counter()

    cl.enqueue_copy(queue, a_buf, a)
    cl.enqueue_copy(queue, b_buf, b)

    events = []

    for i in range(iterations):
        event = kernel(
            queue, (n,), None, a_buf, b_buf
        )
        events.append(event)

    cl.enqueue_copy(queue, result, a_buf).wait()

    total_times.append(time.perf_counter() - start)

    gpu_times.append(sum(
        (e.profile.end - e.profile.start) * 1e-9
        for e in events
    ))

    np.testing.assert_allclose(
        expected, result,
        rtol=1e-6, atol=1e-7
    )

cpu = float(np.median(cpu_times))
gpu = float(np.median(gpu_times))
total = float(np.median(total_times))

error = np.max(np.abs(expected - result))

print("\n--- PERSISTENT COMPUTE RESULTS ---")
print(f"CPU NumPy: {cpu * 1000:.3f} ms")
print(f"GPU kernels: {gpu * 1000:.3f} ms")
print(f"GPU with transfers: {total * 1000:.3f} ms")
print(f"Kernel speedup: {cpu / gpu:.2f}x")
print(f"End-to-end speedup: {cpu / total:.2f}x")
print(f"Maximum error: {error}")
print("Validation: PASS")

print("\nCud4All Ignition: SUCCESS")
