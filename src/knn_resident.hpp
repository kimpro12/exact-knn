#pragma once
// EXTENSION beyond MASTER_SPEC ("resident / batched" scenario). The spec's contract is one
// query per call with X on the host, which on this hardware is bounded by the PCIe copy of X.
// Real vector-search deployments instead upload X to the GPU once and answer many queries;
// this header provides that scenario, plus the strongest CPU counterpart for a fair comparison.
// Results follow the same contract as V2 (exact, (distance2, id) order, 1 <= k <= min(N, 32)).

#include <cstddef>
#include <memory>
#include <vector>

#include "knn_api.hpp"

namespace knn {
namespace resident {

// X lives on the GPU for the lifetime of the index (uploaded once in the constructor).
class GpuIndex {
public:
    GpuIndex(const std::vector<float>& X, int N, int D);
    ~GpuIndex();
    GpuIndex(const GpuIndex&) = delete;
    GpuIndex& operator=(const GpuIndex&) = delete;

    int size() const;
    int dim() const;

    // Q holds nq queries row-major (nq*D floats). Returns nq lists of k neighbors.
    // Only Q goes host->device and only nq*k Neighbors come back. gpu_ms (optional) receives
    // the CUDA-event time from the Q upload to the results download.
    std::vector<std::vector<Neighbor>> search(const std::vector<float>& Q, int nq, int k,
                                              double* gpu_ms = nullptr) const;

    // Distance kernel selection (for experiments/tests): 0 = auto (warp-per-row for small
    // batches, shared-memory tiles for >= 8 queries), 1 = the spec's thread-per-row kernel,
    // 2 = warp-per-row (coalesced), 3 = tiled.
    void set_distance_kernel(int which);
    // Max queries processed per device pass (bounds the nq*N distance buffer). 0 = auto.
    void set_max_query_batch(int q);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Strongest CPU counterpart: multithreaded, X processed in cache-sized row blocks that are
// reused across all queries, AVX2-vectorized distance (this file is built with -march=native).
// Accepts 1 <= k <= N.
std::vector<std::vector<Neighbor>> cpu_batch_knn(const std::vector<float>& X, const std::vector<float>& Q,
                                                 int N, int D, int nq, int k, int threads = 0);

}  // namespace resident
}  // namespace knn
