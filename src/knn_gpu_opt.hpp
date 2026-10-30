#pragma once
// EXTENSION beyond MASTER_SPEC: an optimized variant of V2 with the same inputs, validation,
// k limits and results as knn::knn_gpu_v2. It is NOT part of the frozen public API
// (include/knn_api.hpp) and is reported separately from the spec's V0/V1/V2.
//
// What changes versus V2 (all host/transfer side; the distance and Top-k kernels are shared):
//   1. X is staged through two pinned host buffers in chunks and copied with async H2D on two
//      streams, so the copy of chunk c+1 overlaps the distance kernel of chunk c.
//   2. The NaN/Inf validation of X is fused into that staging copy (no separate full scan).
//   3. Device buffers, pinned buffers, streams and events are cached across calls (grow-only),
//      so steady-state calls do no cudaMalloc/cudaFree. Memory stays allocated until
//      release_gpu_opt_resources() or process exit.
//
// GpuTimings semantics for this variant: h2d_ms = pipelined H2D + distance span (overlapped),
// distance_ms = 0 (contained in h2d_ms), topk_ms and d2h_ms as in V2.

#include <cstddef>
#include <vector>

#include "knn_api.hpp"

namespace knn {
namespace opt {

std::vector<Neighbor> knn_gpu_v2_opt(const std::vector<float>& X, const std::vector<float>& q,
                                     int N, int D, int k, GpuTimings* timings = nullptr);

// Staging chunk size in bytes (default 4 MiB). Exposed so tests can force many chunks.
void set_chunk_bytes(std::size_t bytes);
std::size_t chunk_bytes();

// Frees all cached device/pinned memory, streams and events.
void release_gpu_opt_resources();

}  // namespace opt
}  // namespace knn
