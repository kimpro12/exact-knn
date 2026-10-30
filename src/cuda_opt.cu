// V1-opt / V2-opt (extensions, see knn_gpu_opt.hpp): V1 and V2 with a chunked pinned-memory
// H2D pipeline, validation fused into staging, and cached device resources. The distance and
// selection algorithms are unchanged: V1-opt still copies all N distances back and selects on
// the CPU; V2-opt still runs the hierarchical block Top-k on the device and returns k results.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_common.cuh"
#include "knn_gpu_opt.hpp"
#include "knn_validate.hpp"

namespace knn {
namespace opt {
namespace {

using namespace cuda_detail;

// 4 MiB measured best on RTX 3060 + Ryzen 5600X, PCIe x16 (1/4/16/64 MiB swept).
constexpr std::size_t kDefaultChunkBytes = std::size_t{4} << 20;
std::atomic<std::size_t> g_chunk_bytes{kDefaultChunkBytes};

template <class T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) KNN_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T), cudaHostAllocDefault));
    }
    ~PinnedBuffer() {
        if (ptr_) cudaFreeHost(ptr_);
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        if (this != &o) {
            if (ptr_) cudaFreeHost(ptr_);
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

class Stream {
public:
    Stream() { KNN_CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t get() const { return s_; }

private:
    cudaStream_t s_{};
};

// Grow-only reallocation: keeps the buffer when it is already large enough.
template <class Buf>
void ensure(Buf& b, std::size_t n) {
    if (b.size() < n) {
        b = Buf();   // free first so peak memory is not old + new
        b = Buf(n);
    }
}

struct Resources {
    std::mutex mu;
    DeviceBuffer<float> X, q, dist;
    DeviceBuffer<Neighbor> ping, pong, out;
    PinnedBuffer<float> stage[2];
    PinnedBuffer<Neighbor> result;
    std::unique_ptr<Stream> stream[2];
    std::unique_ptr<Event> staged[2];  // H2D out of stage[b] has completed
    std::unique_ptr<Event> s1_done;
};

// Intentionally leaked: avoids CUDA calls from static destructors after the runtime shuts down.
Resources& resources() {
    static Resources* r = new Resources;
    return *r;
}

// Copies n floats into pinned staging memory and reports whether any was NaN/Inf (fused
// validation: X is read once). Branch-free so it vectorizes.
std::uint32_t copy_and_check(float* dst, const float* src, std::size_t n) {
    std::uint32_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, src + i, sizeof bits);
        bad |= static_cast<std::uint32_t>((bits & 0x7f800000u) == 0x7f800000u);
        dst[i] = src[i];
    }
    return bad;
}

}  // namespace

void set_chunk_bytes(std::size_t bytes) { g_chunk_bytes = std::max<std::size_t>(bytes, sizeof(float)); }
std::size_t chunk_bytes() { return g_chunk_bytes; }

void release_gpu_opt_resources() {
    Resources& r = resources();
    std::lock_guard<std::mutex> lock(r.mu);
    for (auto& s : r.stream)
        if (s) cudaStreamSynchronize(s->get());
    r.X = {};
    r.q = {};
    r.dist = {};
    r.ping = {};
    r.pong = {};
    r.out = {};
    r.stage[0] = {};
    r.stage[1] = {};
    r.result = {};
    for (auto& e : r.staged) e.reset();
    r.s1_done.reset();
    for (auto& s : r.stream) s.reset();
}

namespace {

// Creates the cached streams/events on first use and returns stream 0. Caller holds r.mu.
cudaStream_t init_streams(Resources& r) {
    if (!r.stream[0]) {
        for (int b = 0; b < 2; ++b) {
            r.stream[b] = std::make_unique<Stream>();
            r.staged[b] = std::make_unique<Event>();
        }
        r.s1_done = std::make_unique<Event>();
    }
    return r.stream[0]->get();
}

// Sizes the cache, then enqueues q + the chunked H2D/distance pipeline for all of X. On return
// d_dist is complete on stream 0 (stream 0 waits for stream 1); X has been checked for NaN/Inf
// during staging. `scratch` = ping/pong elements (0 for V1-opt). Caller holds r.mu and has
// called init_streams().
void enqueue_distance_pipeline(Resources& r, const std::vector<float>& X, const std::vector<float>& q,
                               int N, int D, std::size_t scratch) {
    const cudaStream_t s0 = r.stream[0]->get();
    const cudaStream_t s1 = r.stream[1]->get();
    // A previous call that threw may have left work queued that uses the cached buffers.
    KNN_CUDA_CHECK(cudaStreamSynchronize(s0));
    KNN_CUDA_CHECK(cudaStreamSynchronize(s1));

    const std::size_t n = static_cast<std::size_t>(N);
    const std::size_t d = static_cast<std::size_t>(D);
    const std::size_t chunk_rows = std::max<std::size_t>(1, g_chunk_bytes / (d * sizeof(float)));
    const std::size_t stage_elems = std::min(chunk_rows, n) * d;

    ensure(r.X, n * d);
    ensure(r.q, d);
    ensure(r.dist, n);
    ensure(r.ping, scratch);
    ensure(r.pong, scratch);
    ensure(r.out, static_cast<std::size_t>(detail::kGpuMaxK));
    ensure(r.result, static_cast<std::size_t>(detail::kGpuMaxK));
    ensure(r.stage[0], stage_elems);
    ensure(r.stage[1], stage_elems);

    KNN_CUDA_CHECK(cudaMemcpy(r.q.get(), q.data(), d * sizeof(float), cudaMemcpyHostToDevice));

    // Pipeline: stage chunk c on the host while chunk c-1 is in flight on the other stream.
    std::uint32_t bad = 0;
    std::size_t c = 0;
    for (std::size_t row0 = 0; row0 < n; row0 += chunk_rows, ++c) {
        const int b = static_cast<int>(c % 2);
        const cudaStream_t s = r.stream[b]->get();
        const std::size_t rows = std::min(chunk_rows, n - row0);
        const std::size_t elems = rows * d;
        if (c >= 2) KNN_CUDA_CHECK(cudaEventSynchronize(r.staged[b]->get()));  // stage[b] free again
        bad |= copy_and_check(r.stage[b].get(), X.data() + row0 * d, elems);
        KNN_CUDA_CHECK(cudaMemcpyAsync(r.X.get() + row0 * d, r.stage[b].get(), elems * sizeof(float),
                                       cudaMemcpyHostToDevice, s));
        r.staged[b]->record(s);
        launch_distances(r.X.get() + row0 * d, r.q.get(), static_cast<int>(rows), D, r.dist.get() + row0, s);
    }
    r.s1_done->record(s1);
    KNN_CUDA_CHECK(cudaStreamWaitEvent(s0, r.s1_done->get(), 0));
    if (bad) {
        KNN_CUDA_CHECK(cudaStreamSynchronize(s0));
        detail::validate_finite(X, "X");  // locates the offending index and throws
        throw std::invalid_argument("knn: X contains NaN/Inf");
    }
}

}  // namespace

std::vector<Neighbor> knn_gpu_v1_opt(const std::vector<float>& X, const std::vector<float>& q,
                                     int N, int D, int k, GpuTimings* timings) {
    detail::validate_shape(X, q, N, D);
    detail::validate_k(k, N, detail::kGpuMaxK);
    detail::validate_finite(q, "q");  // X is validated during staging

    Resources& r = resources();
    std::vector<float> distances(static_cast<std::size_t>(N));
    {
        std::lock_guard<std::mutex> lock(r.mu);
        const cudaStream_t s0 = init_streams(r);
        StageTimer t(timings != nullptr);
        t.mark(0, s0);
        enqueue_distance_pipeline(r, X, q, N, D, 0);
        t.mark(1, s0);
        t.mark(2, s0);
        t.mark(3, s0);  // no GPU Top-k in V1
        // Like V1: all N distances go back to the host.
        KNN_CUDA_CHECK(cudaMemcpyAsync(distances.data(), r.dist.get(), distances.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, s0));
        t.mark(4, s0);
        KNN_CUDA_CHECK(cudaStreamSynchronize(s0));
        if (timings) {
            t.sync_last();
            timings->h2d_ms = t.between(0, 1);  // pipelined H2D + distance (overlapped)
            timings->distance_ms = 0.0;         // contained in h2d_ms
            timings->topk_ms = 0.0;             // Top-k runs on the CPU in V1
            timings->d2h_ms = t.between(3, 4);
        }
    }
    return select_topk_cpu(distances, k);
}

std::vector<Neighbor> knn_gpu_v2_opt(const std::vector<float>& X, const std::vector<float>& q,
                                     int N, int D, int k, GpuTimings* timings) {
    detail::validate_shape(X, q, N, D);
    detail::validate_k(k, N, detail::kGpuMaxK);
    detail::validate_finite(q, "q");  // X is validated during staging

    Resources& r = resources();
    std::lock_guard<std::mutex> lock(r.mu);
    const cudaStream_t s0 = init_streams(r);
    StageTimer t(timings != nullptr);
    t.mark(0, s0);
    enqueue_distance_pipeline(r, X, q, N, D, topk_scratch_size(N, k));
    t.mark(1, s0);
    t.mark(2, s0);

    launch_hierarchical_topk(r.dist.get(), N, k, r.ping.get(), r.pong.get(), r.out.get(), s0);
    t.mark(3, s0);
    KNN_CUDA_CHECK(cudaMemcpyAsync(r.result.get(), r.out.get(), k * sizeof(Neighbor), cudaMemcpyDeviceToHost, s0));
    t.mark(4, s0);
    KNN_CUDA_CHECK(cudaStreamSynchronize(s0));

    if (timings) {
        t.sync_last();
        timings->h2d_ms = t.between(0, 1);  // pipelined H2D + distance (overlapped)
        timings->distance_ms = 0.0;         // contained in h2d_ms
        timings->topk_ms = t.between(2, 3);
        timings->d2h_ms = t.between(3, 4);
    }
    std::vector<Neighbor> result(r.result.get(), r.result.get() + k);
    check_final_ids(result.data(), N, k);
    return result;
}

}  // namespace opt
}  // namespace knn
