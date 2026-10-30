// V2: full-GPU exact kNN = GPU distances + hierarchical block Top-k on the device.
// The host only validates, allocates, launches, synchronizes and copies the final k results.
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_common.cuh"
#include "knn_api.hpp"
#include "knn_validate.hpp"

namespace knn {
namespace cuda_detail {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = kBlock / kWarp;
static_assert(kBlock % kWarp == 0 && kWarpsPerBlock <= kWarp, "block must fit a two-level warp reduction");
static_assert(detail::kGpuMaxK < kBlock, "k must stay below B so every stage shrinks the candidate set");

// Same strict (distance2, id) order as the CPU. The sentinel (INF, INT_MAX) sorts after every
// valid candidate because valid ids are < N <= INT_MAX.
__device__ __forceinline__ bool cand_less(float da, int ia, float db, int ib) {
    return da < db || (da == db && ia < ib);
}

// Warp-level argmin over (distance2, id); 'slot' travels with the value so the block knows
// which shared position won, independently of the original id. Result valid in lane 0.
__device__ __forceinline__ void warp_argmin(float& d, int& id, int& slot) {
    constexpr unsigned kFull = 0xffffffffu;
    for (int off = kWarp / 2; off > 0; off >>= 1) {
        const float od = __shfl_down_sync(kFull, d, off);
        const int oid = __shfl_down_sync(kFull, id, off);
        const int oslot = __shfl_down_sync(kFull, slot, off);
        if (cand_less(od, oid, d, id)) {
            d = od;
            id = oid;
            slot = oslot;
        }
    }
}

// Each block owns up to B=256 consecutive candidates (one per thread, padded with sentinels
// past n, so nothing is read out of bounds) and writes exactly k slots out[block*k + r]:
// k rounds of block-wide argmin; after each round the winning slot becomes a sentinel.
// A block with fewer than k valid candidates emits sentinels in its trailing slots.
//
// kFromDistances: first stage reads the raw distance array, where original id == index.
// Later stages read Neighbor candidates that carry their original ids forward.
//
// Exactness: an element dropped by a block has >= k smaller candidates in that same block,
// so it cannot belong to the global Top-k.
template <bool kFromDistances>
__global__ void block_topk_kernel(const float* __restrict__ dist, const Neighbor* __restrict__ in,
                                  int n, int k, Neighbor* __restrict__ out) {
    __shared__ float w_d[kWarpsPerBlock];
    __shared__ int w_id[kWarpsPerBlock];
    __shared__ int w_slot[kWarpsPerBlock];
    __shared__ int s_winner;

    const int tid = threadIdx.x;
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    const long long g = static_cast<long long>(blockIdx.x) * kBlock + tid;

    float my_d = INFINITY;
    int my_id = INT_MAX;
    if (g < n) {
        if (kFromDistances) {
            my_d = dist[g];
            my_id = static_cast<int>(g);
        } else {
            my_d = in[g].distance2;
            my_id = in[g].id;
        }
    }

    // All threads execute the same number of rounds and __syncthreads() (no divergent barriers).
    for (int r = 0; r < k; ++r) {
        float d = my_d;
        int id = my_id;
        int slot = tid;
        warp_argmin(d, id, slot);
        if (lane == 0) {
            w_d[warp] = d;
            w_id[warp] = id;
            w_slot[warp] = slot;
        }
        __syncthreads();

        if (warp == 0) {
            d = lane < kWarpsPerBlock ? w_d[lane] : INFINITY;
            id = lane < kWarpsPerBlock ? w_id[lane] : INT_MAX;
            slot = lane < kWarpsPerBlock ? w_slot[lane] : -1;
            warp_argmin(d, id, slot);
            if (lane == 0) {
                out[static_cast<std::size_t>(blockIdx.x) * k + r] = Neighbor{d, id};
                s_winner = slot;
            }
        }
        __syncthreads();

        // Remove exactly the winning slot (not "every candidate equal to the winner").
        if (tid == s_winner) {
            my_d = INFINITY;
            my_id = INT_MAX;
        }
        // s_winner / w_* are rewritten only after the next round's first barrier, which every
        // thread reaches after reading them here, so no extra barrier is needed.
    }
}

inline unsigned blocks_for(long long n) { return static_cast<unsigned>((n + kBlock - 1) / kBlock); }

std::size_t topk_scratch_size(int N, int k) {
    // Largest intermediate set is the first stage output: ceil(N/B)*k (< N when N > B).
    return N > kBlock ? static_cast<std::size_t>(blocks_for(N)) * k : 0;
}

void launch_hierarchical_topk(const float* d_dist, int N, int k, Neighbor* d_ping, Neighbor* d_pong,
                              Neighbor* d_out, cudaStream_t stream) {
    long long count = N;
    if (count <= kBlock) {
        block_topk_kernel<true><<<1, kBlock, 0, stream>>>(d_dist, nullptr, N, k, d_out);
        KNN_CUDA_CHECK_LAUNCH("block_topk_kernel<final,from distances>");
        return;
    }
    unsigned blocks = blocks_for(count);
    block_topk_kernel<true><<<blocks, kBlock, 0, stream>>>(d_dist, nullptr, N, k, d_ping);
    KNN_CUDA_CHECK_LAUNCH("block_topk_kernel<stage 0>");
    count = static_cast<long long>(blocks) * k;
    Neighbor* src = d_ping;
    Neighbor* dst = d_pong;
    while (count > kBlock) {
        blocks = blocks_for(count);
        const long long next = static_cast<long long>(blocks) * k;
        if (next >= count) throw std::logic_error("knn_gpu_v2: candidate set did not shrink");
        block_topk_kernel<false><<<blocks, kBlock, 0, stream>>>(nullptr, src, static_cast<int>(count), k, dst);
        KNN_CUDA_CHECK_LAUNCH("block_topk_kernel<stage>");
        count = next;
        std::swap(src, dst);
    }
    // Final stage: <= B candidates (may contain sentinels) -> exactly k winners.
    block_topk_kernel<false><<<1, kBlock, 0, stream>>>(nullptr, src, static_cast<int>(count), k, d_out);
    KNN_CUDA_CHECK_LAUNCH("block_topk_kernel<final>");
}

void check_final_ids(const Neighbor* result, int N, int k) {
    // Invariant check (not selection): with N >= k at least k valid candidates survive every stage.
    for (int r = 0; r < k; ++r)
        if (result[r].id < 0 || result[r].id >= N)
            throw std::logic_error("knn_gpu_v2: internal error, sentinel/invalid id in final result at rank " +
                                   std::to_string(r));
}

}  // namespace cuda_detail

std::vector<Neighbor> knn_gpu_v2(const std::vector<float>& X, const std::vector<float>& q,
                                 int N, int D, int k, GpuTimings* timings) {
    using namespace cuda_detail;
    detail::validate_shape(X, q, N, D);
    detail::validate_k(k, N, detail::kGpuMaxK);
    detail::validate_finite(X, "X");
    detail::validate_finite(q, "q");

    const std::size_t n = static_cast<std::size_t>(N);
    const std::size_t nd = n * static_cast<std::size_t>(D);
    const cudaStream_t stream = 0;

    const std::size_t cap = topk_scratch_size(N, k);
    DeviceBuffer<float> d_X(nd), d_q(static_cast<std::size_t>(D)), d_dist(n);
    DeviceBuffer<Neighbor> d_ping(cap), d_pong(cap), d_out(static_cast<std::size_t>(k));
    std::vector<Neighbor> result(static_cast<std::size_t>(k));
    StageTimer t(timings != nullptr);

    t.mark(0, stream);
    KNN_CUDA_CHECK(cudaMemcpyAsync(d_X.get(), X.data(), nd * sizeof(float), cudaMemcpyHostToDevice, stream));
    KNN_CUDA_CHECK(cudaMemcpyAsync(d_q.get(), q.data(), D * sizeof(float), cudaMemcpyHostToDevice, stream));
    t.mark(1, stream);
    launch_distances(d_X.get(), d_q.get(), N, D, d_dist.get(), stream);
    t.mark(2, stream);

    // Hierarchical selection, entirely on the device.
    launch_hierarchical_topk(d_dist.get(), N, k, d_ping.get(), d_pong.get(), d_out.get(), stream);
    t.mark(3, stream);

    // Only the k final neighbors cross back to the host.
    KNN_CUDA_CHECK(cudaMemcpyAsync(result.data(), d_out.get(), k * sizeof(Neighbor), cudaMemcpyDeviceToHost, stream));
    t.mark(4, stream);
    KNN_CUDA_CHECK(cudaStreamSynchronize(stream));

    if (timings) {
        t.sync_last();
        timings->h2d_ms = t.between(0, 1);
        timings->distance_ms = t.between(1, 2);
        timings->topk_ms = t.between(2, 3);
        timings->d2h_ms = t.between(3, 4);
    }

    check_final_ids(result.data(), N, k);
    return result;
}

}  // namespace knn
