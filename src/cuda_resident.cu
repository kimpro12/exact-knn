// Resident/batched GPU exact kNN (extension, see knn_resident.hpp).
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_common.cuh"
#include "knn_resident.hpp"
#include "knn_validate.hpp"

namespace knn {
namespace resident {
namespace {

using namespace cuda_detail;

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kPerThread = 16;                  // candidates each top-k thread holds (sorted)
constexpr int kPerBlock = kThreads * kPerThread;  // 4096 candidates per selection block
static_assert(detail::kGpuMaxK < kPerBlock, "every selection stage must shrink the candidate set");

__device__ __forceinline__ bool less_pair(float da, int ia, float db, int ib) {
    return da < db || (da == db && ia < ib);
}

// ---- distance kernels: dist[qi * N + i] = sum_j (X[i,j] - Q[qi,j])^2 -------------------------

// Coalesced single/few-query kernel: one warp per row, lanes stride over D (each step reads one
// contiguous 128-byte segment), then a warp shuffle reduction. grid = (ceil(N/8), nq).
__global__ void warp_row_distances(const float* __restrict__ X, const float* __restrict__ Q, int N, int D,
                                   float* __restrict__ dist) {
    const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
    const long long row = static_cast<long long>(blockIdx.x) * (kThreads / kWarp) + warp;
    if (row >= N) return;  // whole warp exits together
    const float* x = X + static_cast<std::size_t>(row) * D;
    const float* q = Q + static_cast<std::size_t>(blockIdx.y) * D;
    float acc = 0.0f;
    for (int j = lane; j < D; j += kWarp) {
        const float diff = x[j] - q[j];
        acc += diff * diff;
    }
    for (int off = kWarp / 2; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) dist[static_cast<std::size_t>(blockIdx.y) * N + row] = acc;
}

// The spec's thread-per-row kernel, batched over queries (for the coalescing comparison).
__global__ void thread_row_distances(const float* __restrict__ X, const float* __restrict__ Q, int N, int D,
                                     float* __restrict__ dist) {
    const long long row = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* x = X + static_cast<std::size_t>(row) * D;
    const float* q = Q + static_cast<std::size_t>(blockIdx.y) * D;
    float acc = 0.0f;
    for (int j = 0; j < D; ++j) {
        const float diff = x[j] - q[j];
        acc += diff * diff;
    }
    dist[static_cast<std::size_t>(blockIdx.y) * N + row] = acc;
}

// Batched kernel: a 16x16 block computes a 64-row x 64-query tile; each thread owns 4 rows x
// 4 queries. X and Q slices of 16 dimensions are staged in shared memory, so every X element
// loaded from DRAM is reused for 64 queries (compute-bound instead of bandwidth-bound).
// Direct (x - q)^2 accumulation — no ||x||^2 - 2x.q + ||q||^2 expansion, so no cancellation.
constexpr int kTileR = 64, kTileQ = 64, kTileD = 16;
__global__ void tiled_distances(const float* __restrict__ X, const float* __restrict__ Q, int N, int D, int nq,
                                float* __restrict__ dist) {
    __shared__ float xs[kTileD][kTileR + 1];
    __shared__ float qs[kTileD][kTileQ + 1];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const long long r0 = static_cast<long long>(blockIdx.x) * kTileR;
    const int q0 = blockIdx.y * kTileQ;
    float acc[4][4] = {};
    for (int d0 = 0; d0 < D; d0 += kTileD) {
        // 64x16 X tile and 64x16 Q tile, 4 elements each per thread; dimension index fastest.
        for (int e = tid; e < kTileR * kTileD; e += 256) {
            const int r = e / kTileD, d = e % kTileD;
            const long long gr = r0 + r;
            xs[d][r] = (gr < N && d0 + d < D) ? X[static_cast<std::size_t>(gr) * D + d0 + d] : 0.0f;
            const int gq = q0 + r;
            qs[d][r] = (gq < nq && d0 + d < D) ? Q[static_cast<std::size_t>(gq) * D + d0 + d] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < kTileD; ++d) {
            float xr[4], qc[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xr[i] = xs[d][tx + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) qc[j] = qs[d][ty + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float diff = xr[i] - qc[j];
                    acc[i][j] += diff * diff;
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gq = q0 + ty + 16 * j;
        if (gq >= nq) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const long long gr = r0 + tx + 16 * i;  // consecutive tx -> consecutive addresses
            if (gr < N) dist[static_cast<std::size_t>(gq) * N + gr] = acc[i][j];
        }
    }
}

// ---- batched block Top-k ----------------------------------------------------------------------
// blockIdx.y = query. Each thread loads kPerThread candidates of its block (strided, coalesced),
// sorts them in registers, then the block runs k rounds of argmin over the threads' current
// heads; the winning thread advances its head. Output: exactly k slots per block (sentinels
// when the block has fewer valid candidates). Exact for the same reason as V2: anything a block
// drops has >= k smaller candidates in that block.
template <bool kFromDist>
__global__ void batched_topk(const float* __restrict__ dist, const Neighbor* __restrict__ in, int n,
                             std::size_t in_stride, int k, Neighbor* __restrict__ out, std::size_t out_stride) {
    __shared__ float w_d[kThreads / kWarp];
    __shared__ int w_id[kThreads / kWarp];
    __shared__ int w_slot[kThreads / kWarp];
    __shared__ int s_winner;
    const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
    const std::size_t qoff = static_cast<std::size_t>(blockIdx.y) * in_stride;

    float d[kPerThread];
    int id[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const long long g = static_cast<long long>(blockIdx.x) * kPerBlock + j * kThreads + tid;
        d[j] = INFINITY;
        id[j] = INT_MAX;
        if (g < n) {
            if (kFromDist) {
                d[j] = dist[qoff + g];
                id[j] = static_cast<int>(g);
            } else {
                d[j] = in[qoff + g].distance2;
                id[j] = in[qoff + g].id;
            }
        }
    }
    // Register sorting network (odd-even transposition; fully unrolled -> stays in registers).
#pragma unroll
    for (int p = 0; p < kPerThread; ++p)
#pragma unroll
        for (int j = p % 2; j + 1 < kPerThread; j += 2)
            if (less_pair(d[j + 1], id[j + 1], d[j], id[j])) {
                const float td = d[j];
                d[j] = d[j + 1];
                d[j + 1] = td;
                const int ti = id[j];
                id[j] = id[j + 1];
                id[j + 1] = ti;
            }

    int head = 0;
    Neighbor* o = out + static_cast<std::size_t>(blockIdx.y) * out_stride + static_cast<std::size_t>(blockIdx.x) * k;
    for (int r = 0; r < k; ++r) {
        float bd = INFINITY;
        int bid = INT_MAX;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j)
            if (j == head) {
                bd = d[j];
                bid = id[j];
            }
        int bslot = tid;
        for (int off = kWarp / 2; off > 0; off >>= 1) {
            const float od = __shfl_down_sync(0xffffffffu, bd, off);
            const int oid = __shfl_down_sync(0xffffffffu, bid, off);
            const int os = __shfl_down_sync(0xffffffffu, bslot, off);
            if (less_pair(od, oid, bd, bid)) {
                bd = od;
                bid = oid;
                bslot = os;
            }
        }
        if (lane == 0) {
            w_d[warp] = bd;
            w_id[warp] = bid;
            w_slot[warp] = bslot;
        }
        __syncthreads();
        if (warp == 0) {
            bd = lane < kThreads / kWarp ? w_d[lane] : INFINITY;
            bid = lane < kThreads / kWarp ? w_id[lane] : INT_MAX;
            bslot = lane < kThreads / kWarp ? w_slot[lane] : -1;
            for (int off = kWarp / 2; off > 0; off >>= 1) {
                const float od = __shfl_down_sync(0xffffffffu, bd, off);
                const int oid = __shfl_down_sync(0xffffffffu, bid, off);
                const int os = __shfl_down_sync(0xffffffffu, bslot, off);
                if (less_pair(od, oid, bd, bid)) {
                    bd = od;
                    bid = oid;
                    bslot = os;
                }
            }
            if (lane == 0) {
                o[r] = Neighbor{bd, bid};
                s_winner = bslot;
            }
        }
        __syncthreads();
        if (tid == s_winner && head < kPerThread) ++head;  // past the end -> sentinel from now on
    }
}

unsigned sel_blocks(long long n) { return static_cast<unsigned>((n + kPerBlock - 1) / kPerBlock); }

}  // namespace

struct GpuIndex::Impl {
    int N = 0, D = 0;
    DeviceBuffer<float> X;
    int kernel = 0;
    int max_qb = 0;
    // Search scratch, grown on demand.
    mutable std::mutex mu;
    mutable DeviceBuffer<float> Q, dist;
    mutable DeviceBuffer<Neighbor> ping, pong, out;
};

GpuIndex::GpuIndex(const std::vector<float>& X, int N, int D) : impl_(new Impl) {
    detail::validate_shape(X, std::vector<float>(static_cast<std::size_t>(std::max(D, 0))), N, D);
    detail::validate_finite(X, "X");
    impl_->N = N;
    impl_->D = D;
    impl_->X = DeviceBuffer<float>(X.size());
    KNN_CUDA_CHECK(cudaMemcpy(impl_->X.get(), X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));
}

GpuIndex::~GpuIndex() = default;
int GpuIndex::size() const { return impl_->N; }
int GpuIndex::dim() const { return impl_->D; }
void GpuIndex::set_distance_kernel(int which) { impl_->kernel = which; }
void GpuIndex::set_max_query_batch(int q) { impl_->max_qb = q; }

template <class Buf>
static void grow(Buf& b, std::size_t n) {
    if (b.size() < n) {
        b = Buf();
        b = Buf(n);
    }
}

std::vector<std::vector<Neighbor>> GpuIndex::search(const std::vector<float>& Qh, int nq, int k,
                                                    double* gpu_ms) const {
    Impl& m = *impl_;
    const int N = m.N, D = m.D;
    if (nq < 1) throw std::invalid_argument("knn: nq must be >= 1");
    if (Qh.size() != static_cast<std::size_t>(nq) * D)
        throw std::invalid_argument("knn: Q.size()=" + std::to_string(Qh.size()) + " but nq*D=" +
                                    std::to_string(static_cast<std::size_t>(nq) * D));
    detail::validate_k(k, N, detail::kGpuMaxK);
    detail::validate_finite(Qh, "Q");

    std::lock_guard<std::mutex> lock(m.mu);
    // Bound the qb*N distance buffer to ~256 MiB unless overridden.
    int qb_max = m.max_qb > 0 ? m.max_qb
                              : static_cast<int>(std::max<long long>(1, std::min<long long>(1024, (64LL << 20) / N)));
    qb_max = std::min(qb_max, nq);
    const std::size_t cap = static_cast<std::size_t>(sel_blocks(N)) * k;  // per query, stage-0 output
    grow(m.Q, Qh.size());
    grow(m.dist, static_cast<std::size_t>(qb_max) * N);
    grow(m.ping, static_cast<std::size_t>(qb_max) * cap);
    grow(m.pong, static_cast<std::size_t>(qb_max) * cap);
    grow(m.out, static_cast<std::size_t>(nq) * k);

    const cudaStream_t s = 0;
    Event e0, e1;
    e0.record(s);
    KNN_CUDA_CHECK(cudaMemcpyAsync(m.Q.get(), Qh.data(), Qh.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    for (int qbase = 0; qbase < nq; qbase += qb_max) {
        const int qb = std::min(qb_max, nq - qbase);
        const float* dQ = m.Q.get() + static_cast<std::size_t>(qbase) * D;
        int which = m.kernel ? m.kernel : (qb >= 8 ? 3 : 2);
        if (which == 1) {
            thread_row_distances<<<dim3((N + kThreads - 1) / kThreads, qb), kThreads, 0, s>>>(m.X.get(), dQ, N, D,
                                                                                            m.dist.get());
            KNN_CUDA_CHECK_LAUNCH("thread_row_distances");
        } else if (which == 2) {
            warp_row_distances<<<dim3((N + 7) / 8, qb), kThreads, 0, s>>>(m.X.get(), dQ, N, D, m.dist.get());
            KNN_CUDA_CHECK_LAUNCH("warp_row_distances");
        } else {
            tiled_distances<<<dim3((N + kTileR - 1) / kTileR, (qb + kTileQ - 1) / kTileQ), dim3(16, 16), 0, s>>>(
                m.X.get(), dQ, N, D, qb, m.dist.get());
            KNN_CUDA_CHECK_LAUNCH("tiled_distances");
        }

        // Hierarchical batched selection; every query of the batch in each launch.
        Neighbor* outq = m.out.get() + static_cast<std::size_t>(qbase) * k;
        long long count = N;
        if (count <= kPerBlock) {
            batched_topk<true><<<dim3(1, qb), kThreads, 0, s>>>(m.dist.get(), nullptr, N, N, k, outq, k);
            KNN_CUDA_CHECK_LAUNCH("batched_topk<final>");
            continue;
        }
        unsigned blocks = sel_blocks(count);
        std::size_t stride = static_cast<std::size_t>(blocks) * k;
        batched_topk<true><<<dim3(blocks, qb), kThreads, 0, s>>>(m.dist.get(), nullptr, N, N, k, m.ping.get(), stride);
        KNN_CUDA_CHECK_LAUNCH("batched_topk<stage 0>");
        count = static_cast<long long>(stride);
        Neighbor* src = m.ping.get();
        Neighbor* dst = m.pong.get();
        while (count > kPerBlock) {
            blocks = sel_blocks(count);
            const std::size_t next = static_cast<std::size_t>(blocks) * k;
            if (static_cast<long long>(next) >= count) throw std::logic_error("resident: candidate set did not shrink");
            batched_topk<false><<<dim3(blocks, qb), kThreads, 0, s>>>(nullptr, src, static_cast<int>(count), stride, k,
                                                                     dst, next);
            KNN_CUDA_CHECK_LAUNCH("batched_topk<stage>");
            stride = next;
            count = static_cast<long long>(next);
            std::swap(src, dst);
        }
        batched_topk<false><<<dim3(1, qb), kThreads, 0, s>>>(nullptr, src, static_cast<int>(count), stride, k, outq, k);
        KNN_CUDA_CHECK_LAUNCH("batched_topk<final>");
    }

    std::vector<Neighbor> flat(static_cast<std::size_t>(nq) * k);
    KNN_CUDA_CHECK(cudaMemcpyAsync(flat.data(), m.out.get(), flat.size() * sizeof(Neighbor), cudaMemcpyDeviceToHost, s));
    e1.record(s);
    KNN_CUDA_CHECK(cudaStreamSynchronize(s));
    if (gpu_ms) *gpu_ms = elapsed_ms(e0, e1);

    std::vector<std::vector<Neighbor>> res(nq);
    for (int qi = 0; qi < nq; ++qi) {
        res[qi].assign(flat.begin() + static_cast<std::size_t>(qi) * k, flat.begin() + static_cast<std::size_t>(qi + 1) * k);
        check_final_ids(res[qi].data(), N, k);
    }
    return res;
}

}  // namespace resident
}  // namespace knn
