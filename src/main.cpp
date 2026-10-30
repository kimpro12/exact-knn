// knn_bench CLI (MASTER_SPEC §7).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmark.hpp"
#include "resident_bench.hpp"
#include "datagen.hpp"
#include "gpu_info.hpp"
#include "knn_api.hpp"
#include "knn_gpu_opt.hpp"
#include "knn_resident.hpp"
#include "test_correctness.hpp"

namespace {

void usage() {
    std::puts(
        "usage:\n"
        "  knn_bench --mode cpu|cpu_mt|gpu_v1|gpu_v1_opt|gpu_v2|gpu_v2_opt [--N 100000] [--D 64] [--k 10] [--seed 42]\n"
        "            [--data uniform|grid] [--warmup 1] [--show 32] [--chunk-bytes N (*_opt modes)]\n"
        "  knn_bench --mode gpu_resident [--batch 100] [--kernel 0..3] [--N ..] [--D ..] [--k ..]   (extension)\n"
        "  knn_bench --verify [--seed 42]\n"
        "  knn_bench --suite [--repeat 20] [--warmup 3] [--output bench/results.csv] [--vary-k] [--seed 42]\n"
        "            [--workloads N:D:k,...]\n"
        "  knn_bench --suite-resident [--repeat 5] [--warmup 1] [--queries 1,10,100,1000]\n"
        "            [--output bench/results_resident.csv] [--seed 42]   (extension: X resident on GPU)\n"
        "  knn_bench --info");
}

struct Args {
    std::string mode, data = "uniform", output = "bench/results.csv";
    int N = 100000, D = 64, k = 10, repeat = 20, warmup = -1, show = 32;
    long long chunk_bytes = 0;
    int batch = 1, kernel = 0;
    std::uint64_t seed = 42;
    bool verify = false, suite = false, vary_k = false, info = false, suite_resident = false;
    std::string queries = "1,10,100,1000";
    std::string workloads;
    int loop_max_q = 100;
};

long long to_int(const std::string& flag, const char* v) {
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    if (!end || *end) throw std::invalid_argument("invalid integer for " + flag + ": " + v);
    return x;
}

int to_i32(const std::string& flag, const char* v) {
    const long long x = to_int(flag, v);
    if (x < INT32_MIN || x > INT32_MAX) throw std::invalid_argument(flag + " out of int range");
    return static_cast<int>(x);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + f);
            return argv[++i];
        };
        if (f == "--mode") a.mode = val();
        else if (f == "--N") a.N = to_i32(f, val());
        else if (f == "--D") a.D = to_i32(f, val());
        else if (f == "--k") a.k = to_i32(f, val());
        else if (f == "--seed") a.seed = static_cast<std::uint64_t>(to_int(f, val()));
        else if (f == "--data") a.data = val();
        else if (f == "--warmup") a.warmup = to_i32(f, val());
        else if (f == "--show") a.show = to_i32(f, val());
        else if (f == "--chunk-bytes") a.chunk_bytes = to_int(f, val());
        else if (f == "--batch") a.batch = to_i32(f, val());
        else if (f == "--kernel") a.kernel = to_i32(f, val());
        else if (f == "--repeat") a.repeat = to_i32(f, val());
        else if (f == "--output") a.output = val();
        else if (f == "--verify") a.verify = true;
        else if (f == "--suite") a.suite = true;
        else if (f == "--suite-resident") a.suite_resident = true;
        else if (f == "--queries") a.queries = val();
        else if (f == "--workloads") a.workloads = val();
        else if (f == "--loop-max-q") a.loop_max_q = to_i32(f, val());
        else if (f == "--vary-k") a.vary_k = true;
        else if (f == "--info") a.info = true;
        else if (f == "--help" || f == "-h") { usage(); std::exit(0); }
        else throw std::invalid_argument("unknown argument: " + f);
    }
    return a;
}

// Resident extension demo: upload X once, then answer --batch queries in one search call.
int run_resident(const Args& a) {
    std::string reason;
    if (!knn::detail::gpu_available(&reason)) {
        std::fprintf(stderr, "error: gpu_resident requires a CUDA GPU: %s\n", reason.c_str());
        return 2;
    }
    if (a.N < 1 || a.D < 1 || a.batch < 1) throw std::invalid_argument("--N, --D and --batch must be >= 1");
    const bool grid = a.data == "grid";
    const std::size_t nd = static_cast<std::size_t>(a.N) * a.D, qd = static_cast<std::size_t>(a.batch) * a.D;
    const auto X = grid ? knn::datagen::grid(nd, knn::datagen::x_seed(a.seed))
                        : knn::datagen::uniform(nd, knn::datagen::x_seed(a.seed));
    const auto Q = grid ? knn::datagen::grid(qd, knn::datagen::q_seed(a.seed))
                        : knn::datagen::uniform(qd, knn::datagen::q_seed(a.seed));
    auto t0 = std::chrono::steady_clock::now();
    knn::resident::GpuIndex index(X, a.N, a.D);
    const double build = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    index.set_distance_kernel(a.kernel);
    for (int i = 0; i < (a.warmup >= 0 ? a.warmup : 1); ++i) index.search(Q, a.batch, a.k);
    double gpu_ms = 0.0;
    t0 = std::chrono::steady_clock::now();
    const auto res = index.search(Q, a.batch, a.k, &gpu_ms);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("mode=gpu_resident (extension) N=%d D=%d k=%d batch=%d kernel=%d seed=%llu\n", a.N, a.D, a.k, a.batch,
                a.kernel, static_cast<unsigned long long>(a.seed));
    std::printf("query 0:\n%6s %10s %14s\n", "rank", "id", "dist2");
    for (std::size_t r = 0; r < res[0].size() && static_cast<int>(r) < a.show; ++r)
        std::printf("%6zu %10d %14.8g\n", r, res[0][r].id, res[0][r].distance2);
    std::printf("index_build_ms=%.3f (one-time upload)  search_ms=%.4f for %d queries (%.4f ms/query)  gpu_events_ms=%.4f\n",
                build, ms, a.batch, ms / a.batch, gpu_ms);
    return 0;
}

int run_single(const Args& a) {
    if (a.mode != "cpu" && a.mode != "cpu_mt" && a.mode != "gpu_v1" && a.mode != "gpu_v1_opt" && a.mode != "gpu_v2" &&
        a.mode != "gpu_v2_opt")
        throw std::invalid_argument("--mode must be cpu, cpu_mt, gpu_v1, gpu_v1_opt, gpu_v2 or gpu_v2_opt");
    if (a.data != "uniform" && a.data != "grid") throw std::invalid_argument("--data must be uniform or grid");
    if (a.N < 1 || a.D < 1) throw std::invalid_argument("--N and --D must be >= 1");
    const bool gpu_mode = a.mode != "cpu" && a.mode != "cpu_mt";
    if (gpu_mode) {
        std::string reason;
        if (!knn::detail::gpu_available(&reason)) {
            std::fprintf(stderr, "error: %s requires a CUDA GPU: %s\n", a.mode.c_str(), reason.c_str());
            return 2;
        }
        std::printf("gpu: %s\n", reason.c_str());
    }

    const std::size_t nd = static_cast<std::size_t>(a.N) * static_cast<std::size_t>(a.D);
    const auto X = a.data == "grid" ? knn::datagen::grid(nd, knn::datagen::x_seed(a.seed))
                                    : knn::datagen::uniform(nd, knn::datagen::x_seed(a.seed));
    const auto q = a.data == "grid" ? knn::datagen::grid(a.D, knn::datagen::q_seed(a.seed))
                                    : knn::datagen::uniform(a.D, knn::datagen::q_seed(a.seed));

    auto call = [&](knn::GpuTimings* t) {
        if (a.mode == "cpu") return knn::knn_cpu(X, q, a.N, a.D, a.k);
        if (a.mode == "cpu_mt") return knn::opt::knn_cpu_mt(X, q, a.N, a.D, a.k);
        if (a.mode == "gpu_v1") return knn::knn_gpu_v1(X, q, a.N, a.D, a.k, t);
        if (a.mode == "gpu_v1_opt") return knn::opt::knn_gpu_v1_opt(X, q, a.N, a.D, a.k, t);
        if (a.mode == "gpu_v2") return knn::knn_gpu_v2(X, q, a.N, a.D, a.k, t);
        return knn::opt::knn_gpu_v2_opt(X, q, a.N, a.D, a.k, t);
    };
    if (a.chunk_bytes > 0) knn::opt::set_chunk_bytes(static_cast<std::size_t>(a.chunk_bytes));
    const int warmup = a.warmup >= 0 ? a.warmup : 1;
    for (int i = 0; i < warmup; ++i) call(nullptr);

    knn::GpuTimings t;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<knn::Neighbor> res = call(gpu_mode ? &t : nullptr);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::printf("mode=%s N=%d D=%d k=%d seed=%llu data=%s warmup=%d\n", a.mode.c_str(), a.N, a.D, a.k,
                static_cast<unsigned long long>(a.seed), a.data.c_str(), warmup);
    std::printf("%6s %10s %14s\n", "rank", "id", "dist2");
    for (std::size_t r = 0; r < res.size() && static_cast<int>(r) < a.show; ++r)
        std::printf("%6zu %10d %14.8g\n", r, res[r].id, res[r].distance2);
    if (static_cast<int>(res.size()) > a.show) std::printf("   ... (%zu more)\n", res.size() - a.show);
    std::printf("end_to_end_ms=%.4f  (steady_clock around the API call; excludes data generation)\n", ms);
    if (gpu_mode)
        std::printf("gpu components (CUDA events): h2d_ms=%.4f distance_ms=%.4f topk_ms=%.4f d2h_ms=%.4f\n",
                    t.h2d_ms, t.distance_ms, t.topk_ms, t.d2h_ms);
    if (a.mode.find("_opt") != std::string::npos)
        std::puts("note: *_opt modes are extensions; h2d_ms = overlapped H2D + distance span, distance_ms = 0");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        if (a.info) {
            std::fputs(knn_bench::system_info().c_str(), stdout);
            return 0;
        }
        if (a.verify) return knn_tests::run_correctness_suite(a.seed) == 0 ? 0 : 1;
        if (a.suite_resident) {
            knn_bench::ResidentOptions o;
            o.repeat = a.repeat == 20 ? 5 : a.repeat;
            o.warmup = a.warmup >= 0 ? a.warmup : 1;
            o.output = a.output == "bench/results.csv" ? "bench/results_resident.csv" : a.output;
            o.seed = a.seed;
            o.queries = a.queries;
            o.workloads = a.workloads;
            o.loop_max_q = a.loop_max_q;
            return knn_bench::run_resident_suite(o);
        }
        if (a.suite) {
            knn_bench::SuiteOptions o;
            o.repeat = a.repeat;
            o.warmup = a.warmup >= 0 ? a.warmup : 3;
            o.output = a.output;
            o.vary_k = a.vary_k;
            o.seed = a.seed;
            o.workloads = a.workloads;
            return knn_bench::run_benchmark_suite(o);
        }
        if (a.mode == "gpu_resident") return run_resident(a);
        if (!a.mode.empty()) return run_single(a);
        usage();
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
