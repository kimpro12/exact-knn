#pragma once
// Internal GPU discovery helpers used by tests/benchmark/CLI (not public API).
// Implemented in src/cuda_distances.cu, or src/gpu_unavailable.cpp when KNN_ENABLE_CUDA=OFF.

#include <string>

namespace knn {
namespace detail {

// True when a CUDA device can actually be used. On false, *reason explains why (for SKIP output).
bool gpu_available(std::string* reason);

// One-line device description: name, compute capability, memory, driver/runtime/nvcc versions.
// Returns "none" when no device is usable.
std::string gpu_device_info();

// Device name only ("none" if unavailable); used for the CSV gpu_name column.
std::string gpu_name();

}  // namespace detail
}  // namespace knn
