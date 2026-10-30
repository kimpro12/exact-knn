// Resident/batched scenario benchmark (extension). Every timed number is end-to-end around the
// call that answers all Q queries, measured with steady_clock; X is already in its home memory
// (host RAM for CPU modes, GPU memory for gpu_resident*). Index build (one-time upload) is
// timed separately. Each run is verified against independent V0 references.
#include "resident_bench.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "benchmark.hpp"
#include "check.hpp"
#include "datagen.hpp"
#include "gpu_info.hpp"
#include "knn_api.hpp"
#include "knn_gpu_opt.hpp"
#include "knn_resident.hpp"

namespace knn_bench {
namespace {

using knn::Neighbor;
using Vec = std::vector<float>;
using Lists = std::vector<std::vector<Neighbor>>;
using Clock = std::chrono::steady_clock;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) v.push_back(std::stoi(tok));
    if (v.empty()) throw std::invalid_argument("--queries: empty list");
    return v;
}

}  // namespace

int run_resident_suite(const ResidentOptions& opt) {
    if (opt.repeat < 1 || opt.warmup < 0) throw std::invalid_argument("--repeat must be >= 1, --warmup >= 0");
    const std::vector<int> qs = parse_list(opt.queries);
    struct W { int N, D, k; };
    std::vector<W> workloads = {{100000, 64, 10}, {1000000, 128, 10}};
    if (!opt.workloads.empty()) {
        workloads.clear();
        for (const auto& w : parse_workloads(opt.workloads)) workloads.push_back({w.N, w.D, w.k});
    }

    std::string reason;
    const bool gpu = knn::detail::gpu_available(&reason);
    const std::string gpu_name = gpu ? knn::detail::gpu_name() : "none";
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::printf("== resident/batched benchmark (extension): repeat=%d warmup=%d seed=%llu ==\n%s", opt.repeat,
                opt.warmup, static_cast<unsigned long long>(opt.seed), system_info().c_str());
    if (!gpu) std::printf("GPU unavailable (%s): GPU modes SKIP\n", reason.c_str());

    std::ofstream csv(opt.output);
    if (!csv) throw std::runtime_error("cannot open " + opt.output);
    csv << "mode,N,D,k,Q,seed,repeat,run_index,total_ms,per_query_ms,gpu_ms,verified,gpu_name,notes\n";
    int failures = 0;

    for (const W& w : workloads) {
        const Vec X = knn::datagen::uniform(static_cast<std::size_t>(w.N) * w.D, knn::datagen::x_seed(opt.seed));
        std::unique_ptr<knn::resident::GpuIndex> index;
        if (gpu) {
            // One-time upload, timed separately (not part of any search time).
            std::vector<double> t;
            for (int r = 0; r < opt.warmup + opt.repeat; ++r) {
                index.reset();
                const auto t0 = Clock::now();
                index = std::make_unique<knn::resident::GpuIndex>(X, w.N, w.D);
                const double ms = ms_since(t0);
                if (r < opt.warmup) continue;
                t.push_back(ms);
                csv << "gpu_index_build," << w.N << ',' << w.D << ',' << w.k << ",0," << opt.seed << ',' << opt.repeat
                    << ',' << r - opt.warmup << ',' << ms << ",,,n/a," << gpu_name
                    << ",one-time: validate X + cudaMalloc + H2D of X (pageable)\n";
            }
            std::printf("\nN=%d D=%d: GpuIndex build (one-time upload of X) median %.2f ms\n", w.N, w.D, median(t));
        }

        for (int Q : qs) {
            const Vec Qv = knn::datagen::uniform(static_cast<std::size_t>(Q) * w.D, knn::datagen::q_seed(opt.seed));
            // Independent references: V0 (k+1) for the first queries, untimed.
            const int nref = std::min(Q, 3);
            std::vector<std::vector<Neighbor>> ref;
            for (int qi = 0; qi < nref; ++qi)
                ref.push_back(knn::knn_cpu(X, Vec(Qv.begin() + qi * w.D, Qv.begin() + (qi + 1) * w.D), w.N, w.D, w.k + 1));
            // Rank-wise distance reference for every query (batched CPU, untimed).
            const Lists all_ref = knn::resident::cpu_batch_knn(X, Qv, w.N, w.D, Q, w.k);

            auto verify = [&](const Lists& got, std::string* why) {
                if (static_cast<int>(got.size()) != Q) {
                    *why = "wrong number of lists";
                    return false;
                }
                for (int qi = 0; qi < Q; ++qi) {
                    std::string e = knn_check::check_structure(got[qi], w.N, w.k);
                    if (e.empty() && qi < nref) {
                        int amb = 0;
                        e = knn_check::check_tolerant(got[qi], ref[qi], X,
                                                      Vec(Qv.begin() + qi * w.D, Qv.begin() + (qi + 1) * w.D), w.D,
                                                      w.k, &amb);
                    }
                    for (int r = 0; e.empty() && r < w.k; ++r)
                        if (!knn_check::close(got[qi][r].distance2, all_ref[qi][r].distance2))
                            e = "rank " + std::to_string(r) + " distance differs from cpu_batch";
                    if (!e.empty()) {
                        *why = "query " + std::to_string(qi) + ": " + e;
                        return false;
                    }
                }
                return true;
            };

            struct M { const char* name; bool needs_gpu; int max_q; std::function<Lists(double*)> fn; const char* note; };
            const std::vector<M> modes = {
                {"cpu_mt_loop", false, opt.loop_max_q,
                 [&](double*) {
                     Lists out;
                     for (int qi = 0; qi < Q; ++qi)
                         out.push_back(knn::opt::knn_cpu_mt(
                             X, Vec(Qv.begin() + qi * w.D, Qv.begin() + (qi + 1) * w.D), w.N, w.D, w.k));
                     return out;
                 },
                 "one knn_cpu_mt call per query"},
                {"cpu_batch", false, 1 << 30,
                 [&](double*) { return knn::resident::cpu_batch_knn(X, Qv, w.N, w.D, Q, w.k); },
                 "all queries per call; cache-blocked; AVX2 (-march=native); all hardware threads"},
                {"gpu_v2_opt_loop", true, opt.loop_max_q,
                 [&](double*) {
                     Lists out;
                     for (int qi = 0; qi < Q; ++qi)
                         out.push_back(knn::opt::knn_gpu_v2_opt(
                             X, Vec(Qv.begin() + qi * w.D, Qv.begin() + (qi + 1) * w.D), w.N, w.D, w.k));
                     return out;
                 },
                 "spec-style: X re-uploaded for every query (V2-opt)"},
                {"gpu_resident_threadrow", true, 1 << 30,
                 [&](double* g) {
                     index->set_distance_kernel(1);
                     return index->search(Qv, Q, w.k, g);
                 },
                 "X resident; spec thread-per-row distance kernel; batched top-k"},
                {"gpu_resident", true, 1 << 30,
                 [&](double* g) {
                     index->set_distance_kernel(0);
                     return index->search(Qv, Q, w.k, g);
                 },
                 "X resident; warp-per-row (Q<8) or tiled (Q>=8) distance; batched top-k"},
            };

            std::map<std::string, double> med;
            for (const M& m : modes) {
                if (Q > m.max_q) continue;
                if (m.needs_gpu && !gpu) {
                    csv << m.name << ',' << w.N << ',' << w.D << ',' << w.k << ',' << Q << ',' << opt.seed << ','
                        << opt.repeat << ",-1,,,,skip," << gpu_name << ",SKIP: " << reason << '\n';
                    continue;
                }
                for (int r = 0; r < opt.warmup; ++r) m.fn(nullptr);
                std::vector<double> t;
                int bad = 0;
                for (int r = 0; r < opt.repeat; ++r) {
                    double g = 0.0;
                    const auto t0 = Clock::now();
                    const Lists res = m.fn(m.needs_gpu ? &g : nullptr);
                    const double ms = ms_since(t0);
                    std::string why;
                    const bool ok = verify(res, &why);
                    bad += !ok;
                    t.push_back(ms);
                    csv << m.name << ',' << w.N << ',' << w.D << ',' << w.k << ',' << Q << ',' << opt.seed << ','
                        << opt.repeat << ',' << r << ',' << ms << ',' << ms / Q << ','
                        << (std::string(m.name).rfind("gpu_resident", 0) == 0 ? std::to_string(g) : "") << ','
                        << (ok ? "yes" : "no") << ',' << gpu_name << ',' << (ok ? m.note : why)
                        << (std::string(m.name).rfind("cpu", 0) == 0 ? "; threads=" + std::to_string(hw) : "") << '\n';
                }
                failures += bad;
                med[m.name] = median(t);
                std::printf("N=%-8d D=%-4d Q=%-5d %-24s total %10.3f ms  per query %9.4f ms  %s\n", w.N, w.D, Q, m.name,
                            med[m.name], med[m.name] / Q, bad ? "VERIFY FAIL" : "verified");
            }
            if (med.count("gpu_resident")) {
                std::printf("N=%-8d D=%-4d Q=%-5d speedup gpu_resident vs cpu_batch %.2fx", w.N, w.D, Q,
                            med["cpu_batch"] / med["gpu_resident"]);
                if (med.count("cpu_mt_loop"))
                    std::printf(", vs cpu_mt_loop %.2fx", med["cpu_mt_loop"] / med["gpu_resident"]);
                std::printf("\n");
            }
        }
    }
    std::printf("\nCSV written to %s. Verification failures: %d\n", opt.output.c_str(), failures);
    return failures == 0 ? 0 : 1;
}

}  // namespace knn_bench
