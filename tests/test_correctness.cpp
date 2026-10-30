// Independent correctness suite (CPU_EVAL_SPEC D). Expected values come from hand-computed
// fixtures, rule-based constructions, or an independent brute-force oracle (full sort) —
// never from GPU output.
#include "test_correctness.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "datagen.hpp"
#include "gpu_info.hpp"
#include "knn_api.hpp"
#include "knn_gpu_opt.hpp"
#include "knn_resident.hpp"

namespace knn_tests {
namespace {

using knn::Neighbor;
using Vec = std::vector<float>;
using Result = std::vector<Neighbor>;

// V1OPT/V2OPT are the optimized extensions (knn_gpu_opt.hpp); they must satisfy the same
// contract as V1/V2.
// CPUMT is the multithreaded CPU extension; it must satisfy the same contract as V0.
enum class Mode { CPU, CPUMT, V1, V1OPT, V2, V2OPT };
const Mode kAllModes[] = {Mode::CPU, Mode::CPUMT, Mode::V1, Mode::V1OPT, Mode::V2, Mode::V2OPT};

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::CPU: return "cpu";
        case Mode::CPUMT: return "cpu_mt";
        case Mode::V1: return "gpu_v1";
        case Mode::V1OPT: return "gpu_v1_opt";
        case Mode::V2: return "gpu_v2";
        default: return "gpu_v2_opt";
    }
}
bool is_gpu(Mode m) { return m != Mode::CPU && m != Mode::CPUMT; }

Result run_mode(Mode m, const Vec& X, const Vec& q, int N, int D, int k) {
    switch (m) {
        case Mode::CPU: return knn::knn_cpu(X, q, N, D, k);
        // Odd thread count so slices are uneven; small N forces a single thread.
        case Mode::CPUMT: return knn::opt::knn_cpu_mt(X, q, N, D, k, 7);
        case Mode::V1: return knn::knn_gpu_v1(X, q, N, D, k);
        case Mode::V1OPT: return knn::opt::knn_gpu_v1_opt(X, q, N, D, k);
        case Mode::V2: return knn::knn_gpu_v2(X, q, N, D, k);
        default: return knn::opt::knn_gpu_v2_opt(X, q, N, D, k);
    }
}

struct Ctx {
    int pass = 0, fail = 0, skip = 0;
    bool gpu = false;
    std::string gpu_reason;
    std::uint64_t seed = 42;
};

struct Case {
    const char* id;
    const char* desc;
    std::string seed;  // "fixture" for hand-built inputs
    int N, D, k;
};

void report(Ctx& c, const Case& cs, const char* mode, const std::string& err, bool skipped = false) {
    const char* tag = skipped ? "SKIP" : (err.empty() ? "PASS" : "FAIL");
    std::printf("[%s] %-4s %-10s N=%-7d D=%-4d k=%-3d seed=%-8s %s\n", tag, cs.id, mode, cs.N, cs.D, cs.k,
                cs.seed.c_str(), cs.desc);
    if (skipped) {
        std::printf("       -> reason: %s\n", err.c_str());
        ++c.skip;
    } else if (!err.empty()) {
        std::printf("       -> %s\n", err.c_str());
        ++c.fail;
    } else {
        ++c.pass;
    }
}

// Runs `body(mode)` for each mode; GPU modes are SKIPped (never PASSed) without a usable GPU.
void for_modes(Ctx& c, const Case& cs, const std::function<std::string(Mode)>& body) {
    for (Mode m : kAllModes) {
        if (is_gpu(m) && !c.gpu) {
            report(c, cs, mode_name(m), c.gpu_reason, true);
            continue;
        }
        std::string err;
        try {
            err = body(m);
        } catch (const std::exception& e) {
            err = std::string("unexpected exception: ") + e.what();
        }
        report(c, cs, mode_name(m), err);
    }
}

// Independent oracle: float distances, then a full std::sort (no nth_element shortcut).
Result oracle(const Vec& X, const Vec& q, int N, int D, int k) {
    Result all(N);
    for (int i = 0; i < N; ++i) {
        float acc = 0.0f;
        for (int j = 0; j < D; ++j) {
            const float diff = X[static_cast<std::size_t>(i) * D + j] - q[j];
            acc += diff * diff;
        }
        all[i] = Neighbor{acc, i};
    }
    std::sort(all.begin(), all.end(), [](const Neighbor& a, const Neighbor& b) {
        return a.distance2 != b.distance2 ? a.distance2 < b.distance2 : a.id < b.id;
    });
    all.resize(k);
    return all;
}

std::string both(const std::string& a, const std::string& b) { return !a.empty() ? a : b; }

// Structure + exact match against an expected list.
std::string exact(const Result& got, const Result& want, int N, int k) {
    return both(knn_check::check_structure(got, N, k), knn_check::check_exact(got, want));
}

template <class F>
std::string expect_invalid(F f) {
    try {
        f();
        return "expected std::invalid_argument/overflow_error, no exception thrown";
    } catch (const std::invalid_argument&) {
        return "";
    } catch (const std::overflow_error&) {
        return "";
    } catch (const std::exception& e) {
        return std::string("wrong exception type: ") + e.what();
    }
}

// Overwrite row `dst` of X with `value` (length D).
void set_row(Vec& X, int D, int dst, const Vec& value) {
    std::copy(value.begin(), value.end(), X.begin() + static_cast<std::size_t>(dst) * D);
}
Vec row(const Vec& X, int D, int i) {
    return Vec(X.begin() + static_cast<std::size_t>(i) * D, X.begin() + static_cast<std::size_t>(i + 1) * D);
}

bool contains_id(const Result& r, int id) {
    return std::any_of(r.begin(), r.end(), [id](const Neighbor& n) { return n.id == id; });
}

const Vec kT01X = {0, 0, 1, 1, 4, 4, 2, 0, 0, 3};
const Vec kT01q = {0, 1};

// ---------------------------------------------------------------------------------------------

void t00_checker_selftest(Ctx& c) {
    // The checkers must reject deliberately wrong outputs (CPU_EVAL_SPEC H.3).
    const Result good = {{1, 0}, {1, 1}, {4, 4}};
    struct Bad { const char* what; Result r; };
    const Bad bad[] = {
        {"wrong order", {{1, 1}, {1, 0}, {4, 4}}},
        {"duplicate id", {{1, 0}, {1, 0}, {4, 4}}},
        {"wrong id", {{1, 0}, {1, 1}, {4, 3}}},
        {"wrong distance", {{1, 0}, {1, 1}, {4.5f, 4}}},
        {"too short", {{1, 0}, {1, 1}}},
        {"id out of range", {{1, 0}, {1, 1}, {4, 7}}},
    };
    Case cs{"T00", "checker rejects wrong outputs", "fixture", 5, 2, 3};
    std::string err = exact(good, good, 5, 3);
    for (const auto& b : bad)
        if (err.empty() && exact(b.r, good, 5, 3).empty()) err = std::string("checker accepted: ") + b.what;
    report(c, cs, "checker", err);
}

void t01_manual(Ctx& c) {
    // d2 = [1, 1, 25, 5, 4] -> order 0,1,4,3,2 (tie 0/1 broken by id).
    for_modes(c, {"T01", "manual 5-point example", "fixture", 5, 2, 2}, [](Mode m) {
        return exact(run_mode(m, kT01X, kT01q, 5, 2, 2), {{1, 0}, {1, 1}}, 5, 2);
    });
    for_modes(c, {"T01", "manual 5-point example, full order", "fixture", 5, 2, 5}, [](Mode m) {
        return exact(run_mode(m, kT01X, kT01q, 5, 2, 5), {{1, 0}, {1, 1}, {4, 4}, {5, 3}, {25, 2}}, 5, 5);
    });
}

void t02_single(Ctx& c) {
    for_modes(c, {"T02", "single point", "fixture", 1, 1, 1}, [](Mode m) {
        return exact(run_mode(m, {0.5f}, {-0.5f}, 1, 1, 1), {{1.0f, 0}}, 1, 1);
    });
}

void t03_k_equals_n(Ctx& c) {
    // X_i = ((7i mod 20)/20, 0, 0, 0), q = 0. Rank m holds id 3m mod 20 (3 = 7^-1 mod 20).
    const int N = 20, D = 4, k = 20;
    Vec X(N * D, 0.0f), q(D, 0.0f);
    for (int i = 0; i < N; ++i) X[i * D] = static_cast<float>((7 * i) % N) / 20.0f;
    Result want;
    for (int m = 0; m < N; ++m) {
        const float v = static_cast<float>(m) / 20.0f;
        want.push_back({v * v, (3 * m) % N});
    }
    for_modes(c, {"T03", "k = N = 20, all ids sorted", "fixture", N, D, k},
              [&](Mode m) { return exact(run_mode(m, X, q, N, D, k), want, N, k); });
}

void t04_global_min(Ctx& c) {
    const int N = 10000, D = 32, k = 1;
    Vec X = knn::datagen::uniform(static_cast<std::size_t>(N) * D, knn::datagen::x_seed(c.seed));
    Vec q = knn::datagen::uniform(D, knn::datagen::q_seed(c.seed));
    set_row(X, D, 7777, q);  // planted exact match
    for_modes(c, {"T04", "global min (planted row 7777 == q)", std::to_string(c.seed), N, D, k},
              [&](Mode m) { return exact(run_mode(m, X, q, N, D, k), {{0.0f, 7777}}, N, k); });
}

void t05_equal_distances(Ctx& c) {
    // Far rows (1,1) for i<250 or i%7==0 (d2=2); every other row is at d2=0.25 exactly.
    // The answer is the smallest qualifying ids, which straddle the 256-thread block boundary.
    const int N = 600, D = 2;
    const Vec q = {0, 0};
    const float near[4][2] = {{0.5f, 0}, {-0.5f, 0}, {0, 0.5f}, {0, -0.5f}};
    Vec X(N * D);
    for (int i = 0; i < N; ++i) {
        const bool far = i < 250 || i % 7 == 0;
        X[i * D] = far ? 1.0f : near[i % 4][0];
        X[i * D + 1] = far ? 1.0f : near[i % 4][1];
    }
    for (int k : {10, 32}) {
        Result want;
        for (int i = 0; i < N && static_cast<int>(want.size()) < k; ++i)
            if (!(i < 250 || i % 7 == 0)) want.push_back({0.25f, i});
        for_modes(c, {"T05", "equal distances -> smallest id first", "fixture", N, D, k},
                  [&](Mode m) { return exact(run_mode(m, X, q, N, D, k), want, N, k); });
    }
}

void t06_duplicates(Ctx& c) {
    // Rows 150 and 290 duplicate row 10 and q == row 10: every row equal to q (found by direct
    // comparison) must appear first, at d2=0, in increasing id order.
    const int N = 300, D = 8, k = 5;
    Vec X = knn::datagen::grid(static_cast<std::size_t>(N) * D, knn::datagen::x_seed(c.seed) + 6);
    const Vec q = row(X, D, 10);
    set_row(X, D, 150, q);
    set_row(X, D, 290, q);
    Result zeros;
    for (int i = 0; i < N; ++i)
        if (row(X, D, i) == q) zeros.push_back({0.0f, i});
    const Result ref = oracle(X, q, N, D, k);
    for_modes(c, {"T06", "duplicate vectors with different ids", std::to_string(c.seed), N, D, k}, [&](Mode m) {
        const Result got = run_mode(m, X, q, N, D, k);
        std::string err = exact(got, ref, N, k);
        const std::size_t z = std::min<std::size_t>(zeros.size(), k);
        if (err.empty() && zeros.size() < 3) err = "fixture broken: fewer than 3 duplicates";
        for (std::size_t i = 0; err.empty() && i < z; ++i)
            if (got[i].id != zeros[i].id || got[i].distance2 != 0.0f)
                err = "duplicate not retained at rank " + std::to_string(i) + ": expected " +
                      knn_check::fmt_nb(zeros[i]) + " got " + knn_check::fmt_nb(got[i]);
        return err;
    });
}

void t07_all_zeros(Ctx& c) {
    const int N = 1000, D = 8, k = 16;
    const Vec X(N * D, 0.0f);
    for (float qv : {0.0f, 0.5f}) {
        const Vec q(D, qv);
        Result want;
        for (int i = 0; i < k; ++i) want.push_back({D * qv * qv, i});
        for_modes(c, {"T07", qv == 0 ? "all zeros, q = 0" : "all zeros, q = 0.5 (all d2 = 2)", "fixture", N, D, k},
                  [&](Mode m) { return exact(run_mode(m, X, q, N, D, k), want, N, k); });
    }
}

// Grid data (exact distances) with planted exact matches of q at `planted` ids.
void partial_block_case(Ctx& c, const char* id, const char* desc, int N, int D, int k,
                        const std::vector<int>& planted) {
    Vec X = knn::datagen::grid(static_cast<std::size_t>(N) * D, knn::datagen::x_seed(c.seed) + N);
    const Vec q = knn::datagen::grid(D, knn::datagen::q_seed(c.seed) + N);
    for (int p : planted) set_row(X, D, p, q);
    const Result ref = oracle(X, q, N, D, k);
    for_modes(c, {id, desc, std::to_string(c.seed), N, D, k}, [&](Mode m) {
        const Result got = run_mode(m, X, q, N, D, k);
        std::string err = exact(got, ref, N, k);
        for (int p : planted)
            if (err.empty() && !contains_id(got, p)) err = "planted id " + std::to_string(p) + " missing";
        return err;
    });
}

void t08_t09_partial_blocks(Ctx& c) {
    partial_block_case(c, "T08", "N=257: last block has 1 live entry", 257, 8, 10, {256});
    partial_block_case(c, "T08", "N=257, k=20: last block has 1 live entry", 257, 8, 20, {256});
    partial_block_case(c, "T09", "N=1003: partial last block (235 live)", 1003, 16, 10, {1001, 1002});
    partial_block_case(c, "T09", "N=258: last block has 2 live entries", 258, 8, 16, {256, 257});
}

void t10_random(Ctx& c) {
    // Random float32 in [-1,1]: CPU must equal the oracle exactly (same float formula); GPU is
    // compared with the CPU result under the tolerance policy (FMA/rounding may differ).
    const int cfg[][3] = {{10000, 32, 10}, {100000, 64, 10}};
    for (const auto& w : cfg) {
        const int N = w[0], D = w[1], k = w[2];
        const Vec X = knn::datagen::uniform(static_cast<std::size_t>(N) * D, knn::datagen::x_seed(c.seed));
        const Vec q = knn::datagen::uniform(D, knn::datagen::q_seed(c.seed));
        const Result ref = oracle(X, q, N, D, k + 1);
        const Result ref_k(ref.begin(), ref.begin() + k);
        for_modes(c, {"T10", "random uniform float32", std::to_string(c.seed), N, D, k}, [&](Mode m) {
            const Result got = run_mode(m, X, q, N, D, k);
            if (!is_gpu(m)) return exact(got, ref_k, N, k);
            int amb = 0;
            std::string err = both(knn_check::check_structure(got, N, k),
                                   knn_check::check_tolerant(got, ref, X, q, D, k, &amb));
            if (err.empty() && amb > 0)
                std::printf("       note: %d rank(s) within float tolerance of a neighbour; ids not "
                            "compared there\n", amb);
            return err;
        });
    }
}

void t11_k_values_and_hierarchy(Ctx& c) {
    // Exact grid data so ids/order can be compared exactly, through several hierarchy levels.
    const int D = 16;
    const int cfg[][2] = {{100000, 1}, {100000, 5},  {100000, 10}, {100000, 16}, {100000, 20},
                          {100000, 32}, {1000, 10},  {10000, 1},   {10000, 16},  {256, 32},
                          {300, 32},    {65536, 10}, {65537, 32}};
    for (const auto& w : cfg) {
        const int N = w[0], k = w[1];
        const Vec X = knn::datagen::grid(static_cast<std::size_t>(N) * D, knn::datagen::x_seed(c.seed) + 11);
        const Vec q = knn::datagen::grid(D, knn::datagen::q_seed(c.seed) + 11);
        const Result ref = oracle(X, q, N, D, k);
        for_modes(c, {"T11", "k sweep / multi-stage (exact grid data)", std::to_string(c.seed), N, D, k},
                  [&](Mode m) { return exact(run_mode(m, X, q, N, D, k), ref, N, k); });
    }
}

void t12_invalid_k(Ctx& c) {
    const int N = 100, D = 4;
    const Vec X = knn::datagen::uniform(N * D, 1), q = knn::datagen::uniform(D, 2);
    for (int k : {0, -1, N + 1}) {
        for_modes(c, {"T12", "invalid k rejected", "fixture", N, D, k},
                  [&](Mode m) { return expect_invalid([&] { run_mode(m, X, q, N, D, k); }); });
    }
    // k = 33 > 32: rejected by GPU modes, valid for V0.
    for_modes(c, {"T12", "k=33: GPU rejects, CPU accepts", "fixture", N, D, 33}, [&](Mode m) {
        if (!is_gpu(m)) return knn_check::check_structure(run_mode(m, X, q, N, D, 33), N, 33);
        return expect_invalid([&] { run_mode(m, X, q, N, D, 33); });
    });
    Case cs{"T12", "select_topk_cpu rejects k=0, k>size, empty", "fixture", 3, 0, 0};
    std::string err = expect_invalid([] { knn::select_topk_cpu({1, 2, 3}, 0); });
    if (err.empty()) err = expect_invalid([] { knn::select_topk_cpu({1, 2, 3}, 4); });
    if (err.empty()) err = expect_invalid([] { knn::select_topk_cpu({}, 1); });
    report(c, cs, "cpu", err);
}

void t13_invalid_input(Ctx& c) {
    const int N = 10, D = 3, k = 2;
    const Vec X = knn::datagen::uniform(N * D, 3), q = knn::datagen::uniform(D, 4);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    struct Bad { const char* desc; Vec X, q; int N, D; };
    Vec x_nan = X, x_ninf = X, q_inf = q;
    x_nan[17] = nan;
    x_ninf[29] = -inf;
    q_inf[1] = inf;
    const Bad bad[] = {
        {"X too short", Vec(X.begin(), X.end() - 1), q, N, D},
        {"q wrong length", X, Vec(D + 1, 0.0f), N, D},
        {"N = 0", {}, q, 0, D},
        {"D = 0", {}, {}, N, 0},
        {"N, D = INT_MAX (size overflow / mismatch)", {}, {}, INT_MAX, INT_MAX},
        {"NaN in X", x_nan, q, N, D},
        {"-Inf in X", x_ninf, q, N, D},
        {"Inf in q", X, q_inf, N, D},
    };
    for (const auto& b : bad) {
        for_modes(c, {"T13", b.desc, "fixture", b.N, b.D, k},
                  [&](Mode m) { return expect_invalid([&] { run_mode(m, b.X, b.q, b.N, b.D, k); }); });
    }
}

void t14_opt_chunking(Ctx& c) {
    // V1-opt/V2-opt pipeline: force tiny staging chunks (odd row counts, many chunks, both
    // buffers reused) and compare with the oracle; also NaN located in a late chunk.
    const std::size_t saved = knn::opt::chunk_bytes();
    for (Mode m : {Mode::V1OPT, Mode::V2OPT}) {
        const char* mn = mode_name(m);
        const int cfg[][3] = {{10007, 16, 10}, {3001, 8, 32}, {257, 3, 5}};
        for (const auto& w : cfg) {
            const int N = w[0], D = w[1], k = w[2];
            const Vec X = knn::datagen::grid(static_cast<std::size_t>(N) * D, knn::datagen::x_seed(c.seed) + 14);
            const Vec q = knn::datagen::grid(D, knn::datagen::q_seed(c.seed) + 14);
            const Result ref = oracle(X, q, N, D, k);
            for (std::size_t bytes : {std::size_t{4}, std::size_t{4 * 7 * 16}, std::size_t{4096}}) {
                Case cs{"T14", "opt chunked pipeline (tiny chunks)", std::to_string(bytes) + "B", N, D, k};
                if (!c.gpu) {
                    report(c, cs, mn, c.gpu_reason, true);
                    continue;
                }
                std::string err;
                try {
                    knn::opt::set_chunk_bytes(bytes);
                    err = exact(run_mode(m, X, q, N, D, k), ref, N, k);
                } catch (const std::exception& e) {
                    err = std::string("unexpected exception: ") + e.what();
                }
                report(c, cs, mn, err);
            }
        }
        {
            const int N = 5000, D = 8;
            Vec X = knn::datagen::uniform(static_cast<std::size_t>(N) * D, 9);
            const Vec q = knn::datagen::uniform(D, 10);
            X[static_cast<std::size_t>(4990) * D + 3] = std::numeric_limits<float>::quiet_NaN();
            Case cs{"T14", "opt rejects NaN in a late chunk, then still works", "1KiB", N, D, 4};
            if (!c.gpu) {
                report(c, cs, mn, c.gpu_reason, true);
            } else {
                knn::opt::set_chunk_bytes(1024);
                std::string err = expect_invalid([&] { run_mode(m, X, q, N, D, 4); });
                X[static_cast<std::size_t>(4990) * D + 3] = 0.0f;
                if (err.empty()) {
                    try {
                        err = exact(run_mode(m, X, q, N, D, 4), oracle(X, q, N, D, 4), N, 4);
                    } catch (const std::exception& e) {
                        err = std::string("unexpected exception: ") + e.what();
                    }
                }
                report(c, cs, mn, err);
            }
        }
    }
    knn::opt::set_chunk_bytes(saved);
}

void t15_resident(Ctx& c) {
    // Resident/batched extension: every query of a batch must equal the oracle (exact grid
    // data), across all distance kernels, partial tiles, query sub-batches and selection
    // stages. The batched CPU counterpart is checked the same way.
    struct Cfg { int N, D, k, nq; };
    const Cfg cfgs[] = {{20, 4, 20, 3}, {257, 8, 10, 9}, {10007, 16, 32, 70}, {100000, 16, 10, 5}, {4097, 33, 16, 65}};
    for (const Cfg& w : cfgs) {
        const Vec X = knn::datagen::grid(static_cast<std::size_t>(w.N) * w.D, knn::datagen::x_seed(c.seed) + 15);
        const Vec Q = knn::datagen::grid(static_cast<std::size_t>(w.nq) * w.D, knn::datagen::q_seed(c.seed) + 15);
        std::vector<Result> ref;
        for (int qi = 0; qi < w.nq; ++qi)
            ref.push_back(oracle(X, Vec(Q.begin() + qi * w.D, Q.begin() + (qi + 1) * w.D), w.N, w.D, w.k));
        auto check_all = [&](const std::vector<Result>& got) {
            if (static_cast<int>(got.size()) != w.nq) return std::string("wrong number of result lists");
            for (int qi = 0; qi < w.nq; ++qi) {
                const std::string e = exact(got[qi], ref[qi], w.N, w.k);
                if (!e.empty()) return "query " + std::to_string(qi) + ": " + e;
            }
            return std::string();
        };
        const std::string seed = std::to_string(c.seed) + "/q" + std::to_string(w.nq);
        {
            Case cs{"T15", "cpu_batch_knn, all queries vs oracle", seed, w.N, w.D, w.k};
            std::string err;
            try {
                err = check_all(knn::resident::cpu_batch_knn(X, Q, w.N, w.D, w.nq, w.k, 5));
            } catch (const std::exception& e) {
                err = std::string("unexpected exception: ") + e.what();
            }
            report(c, cs, "cpu_batch", err);
        }
        const char* kname[] = {"auto", "thread-row", "warp-row", "tiled"};
        for (int kernel = 0; kernel <= 3; ++kernel) {
            Case cs{"T15", "GpuIndex search, all queries vs oracle", seed, w.N, w.D, w.k};
            const std::string mode = std::string("res_") + kname[kernel];
            if (!c.gpu) {
                report(c, cs, mode.c_str(), c.gpu_reason, true);
                continue;
            }
            std::string err;
            try {
                knn::resident::GpuIndex index(X, w.N, w.D);
                index.set_distance_kernel(kernel);
                err = check_all(index.search(Q, w.nq, w.k));
                if (err.empty() && w.nq > 8) {  // force several query sub-batches (last one < 8)
                    index.set_max_query_batch(w.nq / 2 - 1);
                    err = check_all(index.search(Q, w.nq, w.k));
                }
            } catch (const std::exception& e) {
                err = std::string("unexpected exception: ") + e.what();
            }
            report(c, cs, mode.c_str(), err);
        }
    }
    Case cs{"T15", "GpuIndex rejects k>32, wrong Q size, NaN in Q", "fixture", 100, 4, 33};
    if (!c.gpu) {
        report(c, cs, "res_auto", c.gpu_reason, true);
        return;
    }
    std::string err;
    try {
        const Vec X = knn::datagen::uniform(400, 5);
        knn::resident::GpuIndex index(X, 100, 4);
        Vec Q = knn::datagen::uniform(8, 6);
        err = expect_invalid([&] { index.search(Q, 2, 33); });
        if (err.empty()) err = expect_invalid([&] { index.search(Q, 3, 5); });
        Q[5] = std::numeric_limits<float>::quiet_NaN();
        if (err.empty()) err = expect_invalid([&] { index.search(Q, 2, 5); });
    } catch (const std::exception& e) {
        err = std::string("unexpected exception: ") + e.what();
    }
    report(c, cs, "res_auto", err);
}

void gd_gpu_distances(Ctx& c) {
    // G2: gpu_compute_distances returns all N distances, each within tolerance of the CPU value.
    const int cfg[][2] = {{1, 1}, {5, 2}, {257, 8}, {1003, 16}, {10000, 32}};
    for (const auto& w : cfg) {
        const int N = w[0], D = w[1];
        Case cs{"GD", "gpu_compute_distances vs CPU distances", std::to_string(c.seed), N, D, 0};
        if (!c.gpu) {
            report(c, cs, "gpu", c.gpu_reason, true);
            continue;
        }
        Vec X = N == 5 ? kT01X : knn::datagen::uniform(static_cast<std::size_t>(N) * D, knn::datagen::x_seed(c.seed) + N);
        Vec q = N == 5 ? kT01q : knn::datagen::uniform(D, knn::datagen::q_seed(c.seed) + N);
        std::string err;
        try {
            knn::GpuTimings t;
            const Vec g = knn::gpu_compute_distances(X, q, N, D, &t);
            if (static_cast<int>(g.size()) != N) err = "returned " + std::to_string(g.size()) + " distances";
            double max_err = 0.0;
            for (int i = 0; err.empty() && i < N; ++i) {
                const double ref = knn_check::dist2_double(X, q, D, i);
                max_err = std::max(max_err, std::fabs(g[i] - ref));
                if (!knn_check::close(g[i], ref))
                    err = "distance[" + std::to_string(i) + "] = " + std::to_string(g[i]) + ", expected " +
                          std::to_string(ref);
            }
            if (err.empty() && t.distance_ms <= 0.0) err = "GpuTimings.distance_ms not measured";
            if (err.empty())
                std::printf("       note: max |gpu - exact| = %.3g; h2d %.4f ms, kernel %.4f ms, d2h %.4f ms\n",
                            max_err, t.h2d_ms, t.distance_ms, t.d2h_ms);
        } catch (const std::exception& e) {
            err = std::string("unexpected exception: ") + e.what();
        }
        report(c, cs, "gpu", err);
    }
}

}  // namespace

int run_correctness_suite(std::uint64_t seed) {
    Ctx c;
    c.seed = seed;
    c.gpu = knn::detail::gpu_available(&c.gpu_reason);
    std::printf("== knn correctness suite (seed=%llu) ==\n", static_cast<unsigned long long>(seed));
    std::printf("GPU: %s\n", c.gpu ? c.gpu_reason.c_str() : ("unavailable - GPU cases SKIP: " + c.gpu_reason).c_str());

    t00_checker_selftest(c);
    t01_manual(c);
    t02_single(c);
    t03_k_equals_n(c);
    t04_global_min(c);
    t05_equal_distances(c);
    t06_duplicates(c);
    t07_all_zeros(c);
    t08_t09_partial_blocks(c);
    t10_random(c);
    t11_k_values_and_hierarchy(c);
    t12_invalid_k(c);
    t13_invalid_input(c);
    t14_opt_chunking(c);
    t15_resident(c);
    gd_gpu_distances(c);

    std::printf("== summary: %d PASS, %d FAIL, %d SKIP ==\n", c.pass, c.fail, c.skip);
    return c.fail;
}

}  // namespace knn_tests
