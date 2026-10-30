#pragma once
// Internal input validation shared by CPU (.cpp) and CUDA (.cu) translation units.
// Not part of the public API (include/knn_api.hpp).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace knn {
namespace detail {

// GPU V1/V2 support 1 <= k <= min(N, kGpuMaxK) (MASTER_SPEC §1).
constexpr int kGpuMaxK = 32;

// Checks N, D, buffer lengths and N*D overflow. Throws invalid_argument / overflow_error.
inline void validate_shape(const std::vector<float>& X, const std::vector<float>& q,
                           int N, int D) {
    if (N < 1) throw std::invalid_argument("knn: N must be >= 1 (got " + std::to_string(N) + ")");
    if (D < 1) throw std::invalid_argument("knn: D must be >= 1 (got " + std::to_string(D) + ")");
    const std::size_t n = static_cast<std::size_t>(N);
    const std::size_t d = static_cast<std::size_t>(D);
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(float) / d)
        throw std::overflow_error("knn: N*D*sizeof(float) overflows size_t");
    if (X.size() != n * d)
        throw std::invalid_argument("knn: X.size()=" + std::to_string(X.size()) +
                                    " but N*D=" + std::to_string(n * d));
    if (q.size() != d)
        throw std::invalid_argument("knn: q.size()=" + std::to_string(q.size()) +
                                    " but D=" + std::to_string(D));
}

// Rejects NaN/Inf. Branch-free bit test so the scan vectorizes; locates the index only on failure.
inline void validate_finite(const std::vector<float>& v, const char* name) {
    const float* p = v.data();
    const std::size_t n = v.size();
    std::uint32_t bad = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, p + i, sizeof bits);
        bad |= static_cast<std::uint32_t>((bits & 0x7f800000u) == 0x7f800000u);
    }
    if (!bad) return;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, p + i, sizeof bits);
        if ((bits & 0x7f800000u) == 0x7f800000u)
            throw std::invalid_argument(std::string("knn: ") + name + "[" + std::to_string(i) +
                                        "] is not finite (NaN/Inf rejected)");
    }
}

inline void validate_input(const std::vector<float>& X, const std::vector<float>& q, int N, int D) {
    validate_shape(X, q, N, D);
    validate_finite(X, "X");
    validate_finite(q, "q");
}

// 1 <= k <= N, and k <= max_k when max_k > 0 (GPU limit).
inline void validate_k(int k, int N, int max_k = 0) {
    if (k < 1) throw std::invalid_argument("knn: k must be >= 1 (got " + std::to_string(k) + ")");
    if (k > N)
        throw std::invalid_argument("knn: k=" + std::to_string(k) + " exceeds N=" + std::to_string(N));
    if (max_k > 0 && k > max_k)
        throw std::invalid_argument("knn: k=" + std::to_string(k) +
                                    " exceeds the GPU limit (k <= min(N," + std::to_string(max_k) + "))");
}

}  // namespace detail
}  // namespace knn
