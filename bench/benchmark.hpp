#pragma once
// Benchmark harness shared by `knn_bench --suite`.
#include <cstdint>
#include <string>
#include <vector>

namespace knn_bench {

struct SuiteOptions {
    int repeat = 20;
    int warmup = 3;
    std::string output = "bench/results.csv";
    bool vary_k = false;  // optional N=100000, D=128, k in {1,5,10,16}
    std::uint64_t seed = 42;
    std::string workloads;  // "N:D:k,N:D:k,..." overrides the spec workloads (empty = spec)
};

// Parses "N:D:k,N:D:k" (used by --workloads).
struct WorkloadSpec { int N, D, k; };
std::vector<WorkloadSpec> parse_workloads(const std::string& s);

// Runs the benchmark workloads for cpu / gpu_v1 / gpu_v2 on identical inputs, writes the
// canonical CSV (one row per timed run) plus system_info.txt next to it, prints medians.
// Returns 0 on success, non-zero if any run failed verification.
int run_benchmark_suite(const SuiteOptions& opt);

// Multi-line description of the machine/toolchain ("unknown" where undetectable).
std::string system_info();

}  // namespace knn_bench
