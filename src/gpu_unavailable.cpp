// Compiled ONLY when KNN_ENABLE_CUDA=OFF. The GPU entry points throw instead of returning
// results, so a CPU-only build can never produce (or be mistaken for) GPU output.
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_info.hpp"
#include "knn_api.hpp"
#include "knn_gpu_opt.hpp"

namespace knn {

namespace {
[[noreturn]] void no_cuda(const char* fn) {
    throw std::runtime_error(std::string("knn: ") + fn +
                             " unavailable: built with KNN_ENABLE_CUDA=OFF");
}
}  // namespace

std::vector<float> gpu_compute_distances(const std::vector<float>&, const std::vector<float>&,
                                         int, int, GpuTimings*) {
    no_cuda("gpu_compute_distances");
}

std::vector<Neighbor> knn_gpu_v2(const std::vector<float>&, const std::vector<float>&,
                                 int, int, int, GpuTimings*) {
    no_cuda("knn_gpu_v2");
}

namespace opt {
std::vector<Neighbor> knn_gpu_v1_opt(const std::vector<float>&, const std::vector<float>&,
                                     int, int, int, GpuTimings*) {
    no_cuda("knn_gpu_v1_opt");
}
std::vector<Neighbor> knn_gpu_v2_opt(const std::vector<float>&, const std::vector<float>&,
                                     int, int, int, GpuTimings*) {
    no_cuda("knn_gpu_v2_opt");
}
void set_chunk_bytes(std::size_t) {}
std::size_t chunk_bytes() { return 0; }
void release_gpu_opt_resources() {}
}  // namespace opt

namespace detail {
bool gpu_available(std::string* reason) {
    if (reason) *reason = "built with KNN_ENABLE_CUDA=OFF";
    return false;
}
std::string gpu_device_info() { return "none (built with KNN_ENABLE_CUDA=OFF)"; }
std::string gpu_name() { return "none"; }
}  // namespace detail

}  // namespace knn
