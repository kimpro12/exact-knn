// Strongest CPU counterpart for the resident/batched scenario (extension, see knn_resident.hpp).
// Built with -march=native (see CMakeLists.txt) so the distance loop uses AVX2/FMA.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "knn_api.hpp"
#include "knn_resident.hpp"
#include "knn_validate.hpp"

namespace knn {
namespace resident {
namespace {

inline bool nb_less(const Neighbor& a, const Neighbor& b) {
    return a.distance2 < b.distance2 || (a.distance2 == b.distance2 && a.id < b.id);
}

// 8 independent partial sums let the compiler emit one 8-wide vector op per step.
inline float dist2(const float* x, const float* q, int D) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int j = 0;
    for (; j + 8 <= D; j += 8)
        for (int l = 0; l < 8; ++l) {
            const float diff = x[j + l] - q[j + l];
            acc[l] += diff * diff;
        }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; j < D; ++j) {
        const float diff = x[j] - q[j];
        s += diff * diff;
    }
    return s;
}

// Bounded sorted list of the k best (distance2, id) seen so far.
struct TopK {
    std::vector<Neighbor> v;
    int k;
    explicit TopK(int k_) : k(k_) { v.reserve(k_); }
    void push(float d, int id) {
        const Neighbor nb{d, id};
        if (static_cast<int>(v.size()) == k) {
            if (!nb_less(nb, v.back())) return;
            v.pop_back();
        }
        v.insert(std::upper_bound(v.begin(), v.end(), nb, nb_less), nb);
    }
};

}  // namespace

std::vector<std::vector<Neighbor>> cpu_batch_knn(const std::vector<float>& X, const std::vector<float>& Q,
                                                 int N, int D, int nq, int k, int threads) {
    if (nq < 1) throw std::invalid_argument("knn: nq must be >= 1");
    detail::validate_shape(X, std::vector<float>(static_cast<std::size_t>(std::max(D, 0))), N, D);
    if (Q.size() != static_cast<std::size_t>(nq) * D)
        throw std::invalid_argument("knn: Q.size() != nq*D");
    detail::validate_k(k, N);
    detail::validate_finite(X, "X");
    detail::validate_finite(Q, "Q");
    if (threads <= 0) threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    threads = std::max(1, std::min(threads, N / 1024 + 1));

    // Rows per block so a block (~64 KiB) stays in L2 while every query streams over it.
    const int rows_per_block = std::max(16, static_cast<int>((64 * 1024) / (sizeof(float) * D)));
    std::vector<std::vector<TopK>> local(threads);

    auto work = [&](int t) {
        const int begin = static_cast<int>(static_cast<long long>(N) * t / threads);
        const int end = static_cast<int>(static_cast<long long>(N) * (t + 1) / threads);
        std::vector<TopK> best(nq, TopK(k));
        for (int r0 = begin; r0 < end; r0 += rows_per_block) {
            const int r1 = std::min(end, r0 + rows_per_block);
            for (int qi = 0; qi < nq; ++qi) {
                const float* q = Q.data() + static_cast<std::size_t>(qi) * D;
                TopK& b = best[qi];
                for (int i = r0; i < r1; ++i) b.push(dist2(X.data() + static_cast<std::size_t>(i) * D, q, D), i);
            }
        }
        local[t] = std::move(best);
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();

    std::vector<std::vector<Neighbor>> res(nq);
    for (int qi = 0; qi < nq; ++qi) {
        std::vector<Neighbor> all;
        for (int t = 0; t < threads; ++t) all.insert(all.end(), local[t][qi].v.begin(), local[t][qi].v.end());
        std::sort(all.begin(), all.end(), nb_less);
        all.resize(k);
        res[qi] = std::move(all);
    }
    return res;
}

}  // namespace resident
}  // namespace knn
