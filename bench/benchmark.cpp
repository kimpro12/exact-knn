// Benchmark harness (CPU_EVAL_SPEC B4). End-to-end = steady_clock around the whole public API
// call, from before the call until the result vector is back on the CPU. GpuTimings (CUDA
// events) are reported separately as component timings, never as end-to-end.
#include "benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "check.hpp"
#include "datagen.hpp"
#include "gpu_info.hpp"
#include "knn_api.hpp"
#include "knn_gpu_opt.hpp"

#ifndef KNN_BUILD_TYPE
#define KNN_BUILD_TYPE "unknown"
#endif

namespace knn_bench {
namespace {

using knn::Neighbor;
using Vec = std::vector<float>;
using Clock = std::chrono::steady_clock;

struct Workload { int N, D, k; };

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

std::string first_line_with(const char* path, const std::string& key) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line))
        if (key.empty() || line.rfind(key, 0) == 0) return line;
    return "";
}

std::string after_colon_or_eq(const std::string& s) {
    const auto p = s.find_first_of(":=");
    if (p == std::string::npos) return s.empty() ? "unknown" : s;
    std::string v = s.substr(p + 1);
    v.erase(0, v.find_first_not_of(" \t\""));
    while (!v.empty() && (v.back() == '"' || v.back() == ' ')) v.pop_back();
    return v.empty() ? "unknown" : v;
}

std::string csv_safe(std::string s) {
    for (char& ch : s)
        if (ch == ',' || ch == '\n' || ch == '"') ch = ';';
    return s;
}

std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.4f", v);
    return b;
}

struct Row {
    std::string mode;
    Workload w;
    int run;
    std::string e2e, h2d, dist, topk, d2h, verified, notes;
};

}  // namespace

std::vector<WorkloadSpec> parse_workloads(const std::string& s) {
    std::vector<WorkloadSpec> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        WorkloadSpec w{};
        char c1 = 0, c2 = 0;
        std::stringstream ts(tok);
        if (!(ts >> w.N >> c1 >> w.D >> c2 >> w.k) || c1 != ':' || c2 != ':')
            throw std::invalid_argument("--workloads: expected N:D:k, got '" + tok + "'");
        v.push_back(w);
    }
    if (v.empty()) throw std::invalid_argument("--workloads: empty");
    return v;
}

std::string system_info() {
    std::ostringstream o;
    o << "cpu: " << after_colon_or_eq(first_line_with("/proc/cpuinfo", "model name")) << "\n";
    o << "logical_cpus: " << std::thread::hardware_concurrency() << "\n";
    o << "memory: " << after_colon_or_eq(first_line_with("/proc/meminfo", "MemTotal")) << "\n";
    o << "os: " << after_colon_or_eq(first_line_with("/etc/os-release", "PRETTY_NAME")) << "\n";
    const std::string kern = first_line_with("/proc/sys/kernel/osrelease", "");
    o << "kernel: " << (kern.empty() ? "unknown" : kern) << "\n";
#ifdef __VERSION__
    o << "host_compiler: " << __VERSION__ << "\n";
#else
    o << "host_compiler: unknown\n";
#endif
    o << "build_type: " << KNN_BUILD_TYPE << "\n";
    o << "gpu: " << knn::detail::gpu_device_info() << "\n";
    const std::string nv = first_line_with("/proc/driver/nvidia/version", "NVRM");
    o << "nvidia_driver: " << (nv.empty() ? "unknown" : nv) << "\n";
    o << "cpu_baseline: single-threaded V0 (std::nth_element + std::sort), float32\n";
    return o.str();
}

int run_benchmark_suite(const SuiteOptions& opt) {
    if (opt.repeat < 1 || opt.warmup < 0) throw std::invalid_argument("--repeat must be >= 1, --warmup >= 0");

    std::vector<Workload> workloads = {{10000, 32, 10}, {100000, 64, 10}, {1000000, 128, 10}};
    if (!opt.workloads.empty()) {
        workloads.clear();
        for (const auto& w : parse_workloads(opt.workloads)) workloads.push_back({w.N, w.D, w.k});
    }
    if (opt.vary_k)
        for (int k : {1, 5, 10, 16}) workloads.push_back({100000, 128, k});

    std::string gpu_reason;
    const bool gpu = knn::detail::gpu_available(&gpu_reason);
    const std::string gpu_name = gpu ? knn::detail::gpu_name() : "none";
    const std::string info = system_info();
    std::printf("== knn benchmark suite: repeat=%d warmup=%d seed=%llu ==\n%s", opt.repeat, opt.warmup,
                static_cast<unsigned long long>(opt.seed), info.c_str());
    if (!gpu) std::printf("GPU unavailable (%s): GPU modes are marked SKIP, no times recorded\n", gpu_reason.c_str());

    std::ofstream csv(opt.output);
    if (!csv) throw std::runtime_error("cannot open output file " + opt.output);
    csv << "mode,N,D,k,seed,repeat,run_index,end_to_end_ms,h2d_ms,distance_ms,topk_ms,d2h_ms,verified,gpu_name,notes\n";
    {
        const auto slash = opt.output.find_last_of('/');
        const std::string dir = slash == std::string::npos ? "." : opt.output.substr(0, slash);
        std::ofstream(dir + "/system_info.txt") << info;
    }

    auto emit = [&](const Row& r) {
        csv << r.mode << ',' << r.w.N << ',' << r.w.D << ',' << r.w.k << ',' << opt.seed << ',' << opt.repeat << ','
            << r.run << ',' << r.e2e << ',' << r.h2d << ',' << r.dist << ',' << r.topk << ',' << r.d2h << ','
            << r.verified << ',' << csv_safe(gpu_name) << ',' << csv_safe(r.notes) << '\n';
    };

    using Api = std::function<std::vector<Neighbor>(const Vec&, const Vec&, int, int, int, knn::GpuTimings*)>;
    struct ModeDef { const char* name; bool needs_gpu; Api fn; };
    const ModeDef modes[] = {
        {"cpu", false, [](const Vec& X, const Vec& q, int N, int D, int k, knn::GpuTimings*) {
             return knn::knn_cpu(X, q, N, D, k);
         }},
        // Extension: multithreaded CPU (all hardware threads), a stronger CPU reference point.
        {"cpu_mt", false, [](const Vec& X, const Vec& q, int N, int D, int k, knn::GpuTimings*) {
             return knn::opt::knn_cpu_mt(X, q, N, D, k);
         }},
        {"gpu_v1", true, [](const Vec& X, const Vec& q, int N, int D, int k, knn::GpuTimings* t) {
             return knn::knn_gpu_v1(X, q, N, D, k, t);
         }},
        // Extension beyond the spec: h2d_ms = pipelined H2D+distance span, distance_ms = 0.
        {"gpu_v1_opt", true, [](const Vec& X, const Vec& q, int N, int D, int k, knn::GpuTimings* t) {
             return knn::opt::knn_gpu_v1_opt(X, q, N, D, k, t);
         }},
        {"gpu_v2", true, [](const Vec& X, const Vec& q, int N, int D, int k, knn::GpuTimings* t) {
             return knn::knn_gpu_v2(X, q, N, D, k, t);
         }},
        // Extension beyond the spec: h2d_ms = pipelined H2D+distance span, distance_ms = 0.
        {"gpu_v2_opt", true, [](const Vec& X, const Vec& q, int N, int D, int k, knn::GpuTimings* t) {
             return knn::opt::knn_gpu_v2_opt(X, q, N, D, k, t);
         }},
    };

    int failures = 0;
    std::printf("\n%-20s %-28s %12s %10s %10s %10s %10s %8s\n", "workload", "mode", "median_ms", "h2d", "dist",
                "topk", "d2h", "verified");
    std::map<std::string, double> med;
    for (const Workload& w : workloads) {
        // Same X and q for every mode; generation and the reference are outside timed windows.
        const Vec X = knn::datagen::uniform(static_cast<std::size_t>(w.N) * w.D, knn::datagen::x_seed(opt.seed));
        const Vec q = knn::datagen::uniform(w.D, knn::datagen::q_seed(opt.seed));
        const std::vector<Neighbor> ref = knn::knn_cpu(X, q, w.N, w.D, std::min(w.k + 1, w.N));
        char wl[64];
        std::snprintf(wl, sizeof wl, "N=%d D=%d k=%d", w.N, w.D, w.k);

        for (const ModeDef& m : modes) {
            if (m.needs_gpu && !gpu) {
                emit({m.name, w, -1, "", "", "", "", "", "skip", "SKIP: " + gpu_reason});
                std::printf("%-20s %-28s %12s\n", wl, m.name, "SKIP");
                continue;
            }
            for (int i = 0; i < opt.warmup; ++i) m.fn(X, q, w.N, w.D, w.k, nullptr);

            std::vector<double> e2e, h2d, dist, topk, d2h;
            int bad = 0;
            for (int r = 0; r < opt.repeat; ++r) {
                knn::GpuTimings t;
                const auto t0 = Clock::now();
                const std::vector<Neighbor> res = m.fn(X, q, w.N, w.D, w.k, m.needs_gpu ? &t : nullptr);
                const auto t1 = Clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                int amb = 0;
                std::string err = knn_check::check_structure(res, w.N, w.k);
                if (err.empty()) err = knn_check::check_tolerant(res, ref, X, q, w.D, w.k, &amb);
                if (!err.empty()) ++bad;
                std::string notes = err.empty() ? (amb ? "ambiguous_ranks=" + std::to_string(amb) : "") : err;
                if (m.needs_gpu) notes += std::string(notes.empty() ? "" : "; ") + "gpu components = CUDA events";
                if (std::string(m.name) == "cpu_mt")
                    notes += std::string(notes.empty() ? "" : "; ") + "extension: multithreaded CPU, " +
                             std::to_string(std::thread::hardware_concurrency()) + " threads";
                if (std::string(m.name).find("_opt") != std::string::npos)
                    notes += "; extension: h2d_ms = overlapped H2D+distance, cached device buffers";

                e2e.push_back(ms);
                Row row{m.name, w, r, fmt(ms), "", "", "", "", err.empty() ? "yes" : "no", notes};
                if (m.needs_gpu) {
                    row.h2d = fmt(t.h2d_ms);
                    row.dist = fmt(t.distance_ms);
                    row.topk = fmt(t.topk_ms);
                    row.d2h = fmt(t.d2h_ms);
                    h2d.push_back(t.h2d_ms);
                    dist.push_back(t.distance_ms);
                    topk.push_back(t.topk_ms);
                    d2h.push_back(t.d2h_ms);
                }
                emit(row);
            }
            failures += bad;
            med[std::string(wl) + m.name] = median(e2e);
            if (m.needs_gpu)
                std::printf("%-20s %-28s %12.3f %10.3f %10.3f %10.3f %10.3f %8s\n", wl, m.name, median(e2e),
                            median(h2d), median(dist), median(topk), median(d2h), bad ? "NO" : "yes");
            else
                std::printf("%-20s %-28s %12.3f %10s %10s %10s %10s %8s\n", wl, m.name, median(e2e), "-", "-", "-",
                            "-", bad ? "NO" : "yes");
        }

        // Component only: the CPU Top-k part of V1 on N host distances (not an end-to-end time).
        {
            std::vector<float> d(static_cast<std::size_t>(w.N));
            for (int i = 0; i < w.N; ++i) d[i] = static_cast<float>(knn_check::dist2_double(X, q, w.D, i));
            std::vector<double> ts;
            for (int r = 0; r < opt.warmup + opt.repeat; ++r) {
                const auto t0 = Clock::now();
                const auto res = knn::select_topk_cpu(d, w.k);
                const auto t1 = Clock::now();
                if (res.size() != static_cast<std::size_t>(w.k)) throw std::logic_error("select_topk_cpu size");
                if (r < opt.warmup) continue;
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                ts.push_back(ms);
                emit({"v1_cpu_topk_component", w, r - opt.warmup, "", "", "", fmt(ms), "", "n/a",
                      "component only: select_topk_cpu on N host distances (CPU part of V1); not end-to-end"});
            }
            std::printf("%-20s %-28s %12s %10s %10s %10.3f %10s\n", wl, "  (V1 CPU top-k component)", "-", "-", "-",
                        median(ts), "-");
        }
        if (gpu) {
            const double c = med[std::string(wl) + "cpu"];
            std::printf("%-20s speedup (median CPU / median mode): CPU-MT %.2fx, V1 %.2fx, V1-opt %.2fx, V2 %.2fx, "
                        "V2-opt %.2fx\n",
                        wl, c / med[std::string(wl) + "cpu_mt"], c / med[std::string(wl) + "gpu_v1"],
                        c / med[std::string(wl) + "gpu_v1_opt"], c / med[std::string(wl) + "gpu_v2"],
                        c / med[std::string(wl) + "gpu_v2_opt"]);
        }
    }
    std::printf("\nCSV written to %s (one row per timed run). Verification failures: %d\n", opt.output.c_str(),
                failures);
    return failures == 0 ? 0 : 1;
}

}  // namespace knn_bench
