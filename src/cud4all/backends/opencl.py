"""Experimental OpenCL FP32 compute backend."""

import numpy as np
import pyopencl as cl

from ..selection import select_device, describe_device


SOURCE = """
#define TILE 16

__kernel void add(
    __global const float *a,
    __global const float *b,
    __global float *c,
    const int n)
{
    size_t i = get_global_id(0);

    if (i < n)
        c[i] = a[i] + b[i];
}

__kernel void multiply(
    __global const float *a,
    __global const float *b,
    __global float *c,
    const int n)
{
    size_t i = get_global_id(0);

    if (i < n)
        c[i] = a[i] * b[i];
}

__kernel void matmul(
    __global const float *A,
    __global const float *B,
    __global float *C,
    const int M,
    const int N,
    const int K)
{
    int col = get_global_id(0);
    int row = get_global_id(1);

    int lx = get_local_id(0);
    int ly = get_local_id(1);

    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; t++)
    {
        int ak = t * TILE + lx;
        int bk = t * TILE + ly;

        As[ly][lx] = (row < M && ak < K)
            ? A[row * K + ak] : 0.0f;

        Bs[ly][lx] = (bk < K && col < N)
            ? B[bk * N + col] : 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TILE; k++)
            sum += As[ly][k] * Bs[k][lx];

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < M && col < N)
        C[row * N + col] = sum;
}
"""


class OpenCLBackend:
    name = "opencl"

    def __init__(self):
        devices = [
            d
            for p in cl.get_platforms()
            for d in p.get_devices()
            if d.type & cl.device_type.GPU
        ]

        if not devices:
            raise RuntimeError("No OpenCL GPU detected")

        descriptions = [
            describe_device(device)
            for device in devices
        ]

        selected = select_device(descriptions)

        self.device = devices[
            descriptions.index(selected)
        ]
        self.device_name = self.device.name

        if (
            self.device.max_work_group_size < 256
            or self.device.max_work_item_sizes[0] < 16
            or self.device.max_work_item_sizes[1] < 16
            or self.device.local_mem_size < 2048
        ):
            raise RuntimeError(
                "GPU does not support 16x16 GEMM tiles"
            )

        self.context = cl.Context([self.device])

        self.queue = cl.CommandQueue(
            self.context,
            properties=(
                cl.command_queue_properties.PROFILING_ENABLE
            )
        )

        self.program = cl.Program(
            self.context, SOURCE
        ).build()

        self.add_kernel = self.program.add
        self.multiply_kernel = self.program.multiply
        self.matmul_kernel = self.program.matmul

        self.mf = cl.mem_flags

    def allocate(self, shape):
        size = int(np.prod(shape))

        return cl.Buffer(
            self.context,
            self.mf.READ_WRITE,
            size * 4
        )

    def upload(self, data):
        host = np.ascontiguousarray(
            data, dtype=np.float32
        )

        return cl.Buffer(
            self.context,
            self.mf.READ_WRITE | self.mf.COPY_HOST_PTR,
            hostbuf=host
        )

    def download(self, buffer, shape):
        result = np.empty(shape, dtype=np.float32)

        cl.enqueue_copy(
            self.queue, result, buffer
        ).wait()

        return result

    def add(self, a, b, shape):
        n = int(np.prod(shape))
        result = self.allocate(shape)

        self.add_kernel(
            self.queue, (n,), None,
            a, b, result, np.int32(n)
        )

        return result

    def multiply(self, a, b, shape):
        n = int(np.prod(shape))
        result = self.allocate(shape)

        self.multiply_kernel(
            self.queue, (n,), None,
            a, b, result, np.int32(n)
        )

        return result

    def matmul(self, a, b, a_shape, b_shape):
        m, k = a_shape
        _, n = b_shape

        result = self.allocate((m, n))

        gx = ((n + 15) // 16) * 16
        gy = ((m + 15) // 16) * 16

        self.matmul_kernel(
            self.queue,
            (gx, gy),
            (16, 16),
            a, b, result,
            np.int32(m),
            np.int32(n),
            np.int32(k)
        )

        return result

    def synchronize(self):
        self.queue.finish()
