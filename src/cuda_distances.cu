// CUDA squared-Euclidean distances (used by V1 and V2) + GPU discovery helpers.
#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

#include "cuda_common.cuh"
#include "gpu_info.hpp"
#include "knn_api.hpp"
#include "knn_validate.hpp"

namespace knn {
namespace cuda_detail {

// One thread per data vector (GPU_SPEC B1). Row i is read sequentially by its own thread;
// q is read by every thread at the same address, which the cache broadcasts.
__global__ void distances_kernel(const float* __restrict__ X, const float* __restrict__ q,
                                 int N, int D, float* __restrict__ dist) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float* x = X + static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
    float acc = 0.0f;
    for (int j = 0; j < D; ++j) {
        const float diff = x[j] - q[j];
        acc += diff * diff;  // nvcc may contract to FMA: tiny rounding differences vs CPU
    }
    dist[i] = acc;
}

void launch_distances(const float* d_X, const float* d_q, int N, int D, float* d_dist,
                      cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((static_cast<long long>(N) + kBlock - 1) / kBlock);
    distances_kernel<<<blocks, kBlock, 0, stream>>>(d_X, d_q, N, D, d_dist);
    KNN_CUDA_CHECK_LAUNCH("distances_kernel");
}

}  // namespace cuda_detail

std::vector<float> gpu_compute_distances(const std::vector<float>& X, const std::vector<float>& q,
                                         int N, int D, GpuTimings* timings) {
    using namespace cuda_detail;
    detail::validate_input(X, q, N, D);

    const std::size_t n = static_cast<std::size_t>(N);
    const std::size_t nd = n * static_cast<std::size_t>(D);
    const cudaStream_t stream = 0;  // all copies, kernels and events on the same stream

    DeviceBuffer<float> d_X(nd), d_q(static_cast<std::size_t>(D)), d_dist(n);
    std::vector<float> distances(n);
    StageTimer t(timings != nullptr);

    t.mark(0, stream);
    KNN_CUDA_CHECK(cudaMemcpyAsync(d_X.get(), X.data(), nd * sizeof(float), cudaMemcpyHostToDevice, stream));
    KNN_CUDA_CHECK(cudaMemcpyAsync(d_q.get(), q.data(), D * sizeof(float), cudaMemcpyHostToDevice, stream));
    t.mark(1, stream);
    launch_distances(d_X.get(), d_q.get(), N, D, d_dist.get(), stream);
    t.mark(2, stream);
    t.mark(3, stream);  // no GPU Top-k in V1
    // V1 intentionally copies all N distances back to the host.
    KNN_CUDA_CHECK(cudaMemcpyAsync(distances.data(), d_dist.get(), n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    t.mark(4, stream);
    KNN_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (timings) {
        t.sync_last();
        timings->h2d_ms = t.between(0, 1);
        timings->distance_ms = t.between(1, 2);
        timings->topk_ms = 0.0;
        timings->d2h_ms = t.between(3, 4);
    }
    return distances;
}

namespace detail {

bool gpu_available(std::string* reason) {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        if (reason) *reason = std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err);
        cudaGetLastError();  // clear sticky-free error state
        return false;
    }
    if (count == 0) {
        if (reason) *reason = "no CUDA device found";
        return false;
    }
    // Creating the context proves the device is actually usable (not just enumerated).
    const cudaError_t init = cudaFree(nullptr);
    if (init != cudaSuccess) {
        if (reason) *reason = std::string("CUDA context init failed: ") + cudaGetErrorString(init);
        return false;
    }
    if (reason) *reason = gpu_device_info();
    return true;
}

std::string gpu_name() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return "none";
    return p.name;
}

std::string gpu_device_info() {
    int dev = 0, drv = 0, rt = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return "none";
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%s (CC %d.%d, %.1f GiB, %d SMs) | CUDA driver API %d.%d | runtime %d.%d | nvcc %d.%d",
                  p.name, p.major, p.minor, p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                  p.multiProcessorCount, drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10,
                  __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__);
    return buf;
}

}  // namespace detail
}  // namespace knn
