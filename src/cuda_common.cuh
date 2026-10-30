#pragma once
// Internal CUDA helpers: error checking, RAII device buffers/events, shared kernel launchers.

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "knn_api.hpp"

namespace knn {
namespace cuda_detail {

constexpr int kBlock = 256;  // threads per block for distance and Top-k kernels (B in the spec)

inline void check(cudaError_t err, const char* what, const char* file, int line) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorName(err) +
                                 " (" + cudaGetErrorString(err) + ") at " + file + ":" +
                                 std::to_string(line));
}

#define KNN_CUDA_CHECK(call) ::knn::cuda_detail::check((call), #call, __FILE__, __LINE__)
#define KNN_CUDA_CHECK_LAUNCH(kernel_name) \
    ::knn::cuda_detail::check(cudaGetLastError(), "launch " kernel_name, __FILE__, __LINE__)

template <class T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) KNN_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (ptr_) cudaFree(ptr_);  // never throw from a destructor
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), count_(std::exchange(o.count_, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            if (ptr_) cudaFree(ptr_);
            ptr_ = std::exchange(o.ptr_, nullptr);
            count_ = std::exchange(o.count_, 0);
        }
        return *this;
    }

    T* get() const { return ptr_; }
    std::size_t size() const { return count_; }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

class Event {
public:
    Event() { KNN_CUDA_CHECK(cudaEventCreate(&ev_)); }
    ~Event() { cudaEventDestroy(ev_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(cudaStream_t s) { KNN_CUDA_CHECK(cudaEventRecord(ev_, s)); }
    cudaEvent_t get() const { return ev_; }

private:
    cudaEvent_t ev_{};
};

inline double elapsed_ms(const Event& a, const Event& b) {
    float ms = 0.0f;
    KNN_CUDA_CHECK(cudaEventElapsedTime(&ms, a.get(), b.get()));
    return static_cast<double>(ms);
}

// Five events bracketing H2D | distance | top-k | D2H on one stream. Disabled -> no-ops, so
// untimed calls pay nothing.
class StageTimer {
public:
    explicit StageTimer(bool enabled) : enabled_(enabled) {
        if (enabled_) ev_ = new Event[5];
    }
    ~StageTimer() { delete[] ev_; }
    StageTimer(const StageTimer&) = delete;
    StageTimer& operator=(const StageTimer&) = delete;
    void mark(int i, cudaStream_t s) {
        if (enabled_) ev_[i].record(s);
    }
    double between(int a, int b) const {
        return enabled_ ? elapsed_ms(ev_[a], ev_[b]) : 0.0;
    }
    void sync_last() {
        if (enabled_) KNN_CUDA_CHECK(cudaEventSynchronize(ev_[4].get()));
    }

private:
    bool enabled_;
    Event* ev_ = nullptr;
};

// Defined in cuda_distances.cu: one thread per data vector, dist[i] = ||X_i - q||^2.
void launch_distances(const float* d_X, const float* d_q, int N, int D, float* d_dist,
                      cudaStream_t stream);

// Defined in cuda_topk.cu (shared by V2 and the V2-opt extension).
// Scratch elements needed for each of the two ping-pong candidate buffers.
std::size_t topk_scratch_size(int N, int k);
// Enqueues the full hierarchical block Top-k on `stream`; writes exactly k Neighbors to d_out.
void launch_hierarchical_topk(const float* d_dist, int N, int k, Neighbor* d_ping, Neighbor* d_pong,
                              Neighbor* d_out, cudaStream_t stream);
// Throws if any of the k final ids is a sentinel / out of [0, N).
void check_final_ids(const Neighbor* result, int N, int k);

}  // namespace cuda_detail
}  // namespace knn
