#pragma once

#include <vector>

namespace knn {

struct Neighbor {
    float distance2;
    int id;
};

struct GpuTimings {
    double h2d_ms = 0.0;
    double distance_ms = 0.0;
    double topk_ms = 0.0;
    double d2h_ms = 0.0;
};

// CPU functions (Owner B). V0 allows 1 <= k <= N.
std::vector<Neighbor> select_topk_cpu(const std::vector<float>& distances,
                                      int k);
std::vector<Neighbor> knn_cpu(const std::vector<float>& X,
                              const std::vector<float>& q,
                              int N, int D, int k);

// CUDA distance (Owner A); intentionally returns N distances to host for V1.
std::vector<float> gpu_compute_distances(const std::vector<float>& X,
                                         const std::vector<float>& q,
                                         int N, int D,
                                         GpuTimings* timings = nullptr);

// V1 orchestration (Owner B); GPU distance + CPU selection.
std::vector<Neighbor> knn_gpu_v1(const std::vector<float>& X,
                                 const std::vector<float>& q,
                                 int N, int D, int k,
                                 GpuTimings* timings = nullptr);

// Full GPU V2 (Owner A); distance + hierarchical Top-k on device.
std::vector<Neighbor> knn_gpu_v2(const std::vector<float>& X,
                                 const std::vector<float>& q,
                                 int N, int D, int k,
                                 GpuTimings* timings = nullptr);

}  // namespace knn
