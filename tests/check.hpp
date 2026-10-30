#pragma once
// Result checkers used by the correctness suite and by benchmark verification.
// They only use public data (X, q, results), never GPU internals.

#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_set>
#include <vector>

#include "knn_api.hpp"

namespace knn_check {

// MASTER_SPEC §4 tolerance: |a - ref| <= 1e-4 + 1e-4*|ref|.
inline double tol(double ref) { return 1e-4 + 1e-4 * std::fabs(ref); }
inline bool close(double a, double ref) { return std::fabs(a - ref) <= tol(ref); }

inline std::string fmt_nb(const knn::Neighbor& n) {
    char b[64];
    std::snprintf(b, sizeof b, "(id=%d, d2=%.9g)", n.id, n.distance2);
    return b;
}

// Exact squared distance of row id in double, used to confirm a reported (id, distance2) pair.
inline double dist2_double(const std::vector<float>& X, const std::vector<float>& q, int D, int id) {
    const float* x = X.data() + static_cast<std::size_t>(id) * static_cast<std::size_t>(D);
    double acc = 0.0;
    for (int j = 0; j < D; ++j) {
        const double diff = static_cast<double>(x[j]) - static_cast<double>(q[j]);
        acc += diff * diff;
    }
    return acc;
}

// Structure: exactly k results, ids in [0,N), unique, finite, sorted by (distance2, id).
inline std::string check_structure(const std::vector<knn::Neighbor>& r, int N, int k) {
    if (static_cast<int>(r.size()) != k)
        return "size " + std::to_string(r.size()) + " != k=" + std::to_string(k);
    std::unordered_set<int> seen;
    for (int i = 0; i < k; ++i) {
        if (r[i].id < 0 || r[i].id >= N) return "rank " + std::to_string(i) + " id out of range " + fmt_nb(r[i]);
        if (!std::isfinite(r[i].distance2)) return "rank " + std::to_string(i) + " non-finite " + fmt_nb(r[i]);
        if (!seen.insert(r[i].id).second) return "duplicate id at rank " + std::to_string(i) + " " + fmt_nb(r[i]);
        if (i > 0) {
            const auto& a = r[i - 1];
            const auto& b = r[i];
            if (b.distance2 < a.distance2 || (b.distance2 == a.distance2 && b.id < a.id))
                return "not sorted at rank " + std::to_string(i) + ": " + fmt_nb(a) + " then " + fmt_nb(b);
        }
    }
    return "";
}

// Exact policy (deterministic fixtures): identical ids/order, distances within tolerance.
inline std::string check_exact(const std::vector<knn::Neighbor>& got, const std::vector<knn::Neighbor>& want) {
    if (got.size() != want.size())
        return "size " + std::to_string(got.size()) + " != expected " + std::to_string(want.size());
    for (std::size_t i = 0; i < want.size(); ++i)
        if (got[i].id != want[i].id || !close(got[i].distance2, want[i].distance2))
            return "first mismatch at rank " + std::to_string(i) + ": expected " + fmt_nb(want[i]) +
                   " got " + fmt_nb(got[i]);
    return "";
}

// Numeric policy for random float data. `ref` is the CPU result for k+1 neighbors when
// available (k otherwise). Distances must match rank-by-rank within tolerance; each reported
// distance must match the true distance of its id; ids must match exactly only at ranks whose
// reference distance is separated from its neighbours by more than the tolerance (stable).
inline std::string check_tolerant(const std::vector<knn::Neighbor>& got, const std::vector<knn::Neighbor>& ref,
                                  const std::vector<float>& X, const std::vector<float>& q, int D, int k,
                                  int* ambiguous_ranks) {
    int amb = 0;
    if (static_cast<int>(got.size()) != k) return "size " + std::to_string(got.size()) + " != k";
    for (int i = 0; i < k; ++i) {
        const double rd = ref[i].distance2;
        if (!close(got[i].distance2, rd))
            return "distance mismatch at rank " + std::to_string(i) + ": expected " + fmt_nb(ref[i]) +
                   " got " + fmt_nb(got[i]);
        const double truth = dist2_double(X, q, D, got[i].id);
        if (!close(got[i].distance2, truth))
            return "reported distance does not match id at rank " + std::to_string(i) + ": " + fmt_nb(got[i]) +
                   " true d2=" + std::to_string(truth);
        const double gap = 2.0 * tol(rd);
        const bool stable_prev = i == 0 || rd - ref[i - 1].distance2 > gap;
        const bool has_next = i + 1 < static_cast<int>(ref.size());
        const bool stable_next = !has_next || ref[i + 1].distance2 - rd > gap;
        if (stable_prev && stable_next) {
            if (got[i].id != ref[i].id)
                return "id mismatch at stable rank " + std::to_string(i) + ": expected " + fmt_nb(ref[i]) +
                       " got " + fmt_nb(got[i]);
        } else {
            ++amb;
        }
    }
    if (ambiguous_ranks) *ambiguous_ranks = amb;
    return "";
}

}  // namespace knn_check
