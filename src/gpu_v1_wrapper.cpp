// V1: GPU computes all N distances and copies them back; the CPU selects Top-k.
// This is a staged baseline, not a full-GPU kNN (MASTER_SPEC §3).
#include <stdexcept>
#include <string>
#include <vector>

#include "knn_api.hpp"
#include "knn_validate.hpp"

namespace knn {

std::vector<Neighbor> knn_gpu_v1(const std::vector<float>& X, const std::vector<float>& q,
                                 int N, int D, int k, GpuTimings* timings) {
    // Cheap checks first so an invalid k never pays for a transfer. Finiteness is checked
    // once inside gpu_compute_distances.
    detail::validate_shape(X, q, N, D);
    detail::validate_k(k, N, detail::kGpuMaxK);

    std::vector<float> distances = gpu_compute_distances(X, q, N, D, timings);
    if (distances.size() != static_cast<std::size_t>(N))
        throw std::runtime_error("knn: gpu_compute_distances returned " + std::to_string(distances.size()) +
                                 " distances, expected N=" + std::to_string(N));
    if (timings) timings->topk_ms = 0.0;  // Top-k runs on the CPU in V1.
    return select_topk_cpu(distances, k);
}

}  // namespace knn
