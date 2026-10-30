// V0-MT (extension, see knn_gpu_opt.hpp): multithreaded CPU exact kNN, used only as a stronger
// CPU reference point. Same float formula per row as V0, so distances are bit-identical; each
// thread validates its slice, computes its distances and keeps a local Top-k; the T*k local
// winners are merged with the same strict (distance2, id) order.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "knn_api.hpp"
#include "knn_gpu_opt.hpp"
#include "knn_validate.hpp"

namespace knn {
namespace opt {

namespace {

inline bool neighbor_less(const Neighbor& a, const Neighbor& b) {
    return a.distance2 < b.distance2 || (a.distance2 == b.distance2 && a.id < b.id);
}

}  // namespace

std::vector<Neighbor> knn_cpu_mt(const std::vector<float>& X, const std::vector<float>& q,
                                 int N, int D, int k, int threads) {
    detail::validate_shape(X, q, N, D);
    detail::validate_k(k, N);
    detail::validate_finite(q, "q");
    if (threads <= 0) threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    // Keep slices large enough that thread start-up does not dominate.
    threads = std::max(1, std::min(threads, N / 4096 + 1));

    const std::size_t d = static_cast<std::size_t>(D);
    std::vector<std::vector<Neighbor>> local(threads);
    std::vector<std::uint32_t> bad(threads, 0);

    auto work = [&](int t) {
        const int begin = static_cast<int>(static_cast<long long>(N) * t / threads);
        const int end = static_cast<int>(static_cast<long long>(N) * (t + 1) / threads);
        const float* qp = q.data();
        std::uint32_t b = 0;
        std::vector<Neighbor> part(static_cast<std::size_t>(end - begin));
        for (int i = begin; i < end; ++i) {
            const float* x = X.data() + static_cast<std::size_t>(i) * d;
            float acc = 0.0f;
            for (int j = 0; j < D; ++j) {
                std::uint32_t bits;
                std::memcpy(&bits, x + j, sizeof bits);
                b |= static_cast<std::uint32_t>((bits & 0x7f800000u) == 0x7f800000u);
                const float diff = x[j] - qp[j];
                acc += diff * diff;
            }
            part[i - begin] = Neighbor{acc, i};
        }
        bad[t] = b;
        const std::size_t keep = std::min<std::size_t>(static_cast<std::size_t>(k), part.size());
        if (keep < part.size()) std::nth_element(part.begin(), part.begin() + keep, part.end(), neighbor_less);
        part.resize(keep);
        local[t] = std::move(part);
    };

    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (int t = 1; t < threads; ++t) pool.emplace_back(work, t);
    work(0);
    for (auto& th : pool) th.join();

    for (std::uint32_t b : bad)
        if (b) {
            detail::validate_finite(X, "X");  // locates the offending index and throws
            throw std::invalid_argument("knn: X contains NaN/Inf");
        }

    std::vector<Neighbor> merged;
    merged.reserve(static_cast<std::size_t>(threads) * k);
    for (auto& part : local) merged.insert(merged.end(), part.begin(), part.end());
    if (static_cast<std::size_t>(k) < merged.size())
        std::nth_element(merged.begin(), merged.begin() + k, merged.end(), neighbor_less);
    merged.resize(k);
    std::sort(merged.begin(), merged.end(), neighbor_less);
    return merged;
}

}  // namespace opt
}  // namespace knn
