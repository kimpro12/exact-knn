// V0: CPU exact kNN and the CPU Top-k selection shared with V1.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "knn_api.hpp"
#include "knn_validate.hpp"

namespace knn {

namespace {

// Strict total order (distance2, id); no epsilon (MASTER_SPEC §1).
inline bool neighbor_less(const Neighbor& a, const Neighbor& b) {
    return a.distance2 < b.distance2 || (a.distance2 == b.distance2 && a.id < b.id);
}

}  // namespace

std::vector<Neighbor> select_topk_cpu(const std::vector<float>& distances, int k) {
    if (distances.empty()) throw std::invalid_argument("knn: select_topk_cpu: distances is empty");
    if (distances.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("knn: select_topk_cpu: more than INT_MAX distances");
    const int n = static_cast<int>(distances.size());
    detail::validate_k(k, n);

    std::vector<Neighbor> all(distances.size());
    for (int i = 0; i < n; ++i) {
        // NaN would break the strict weak ordering required by nth_element/sort.
        if (std::isnan(distances[i]))
            throw std::invalid_argument("knn: select_topk_cpu: distances[" + std::to_string(i) + "] is NaN");
        all[i] = Neighbor{distances[i], i};
    }

    if (k < n) {
        std::nth_element(all.begin(), all.begin() + k, all.end(), neighbor_less);
        std::sort(all.begin(), all.begin() + k, neighbor_less);
        all.resize(k);
    } else {
        std::sort(all.begin(), all.end(), neighbor_less);
    }
    return all;
}

std::vector<Neighbor> knn_cpu(const std::vector<float>& X, const std::vector<float>& q,
                              int N, int D, int k) {
    detail::validate_shape(X, q, N, D);
    detail::validate_k(k, N);
    detail::validate_finite(X, "X");
    detail::validate_finite(q, "q");

    std::vector<float> distances(static_cast<std::size_t>(N));
    const float* qp = q.data();
    for (int i = 0; i < N; ++i) {
        const float* x = X.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
        float acc = 0.0f;
        for (int j = 0; j < D; ++j) {
            const float diff = x[j] - qp[j];
            acc += diff * diff;
        }
        distances[i] = acc;
    }
    return select_topk_cpu(distances, k);
}

}  // namespace knn
