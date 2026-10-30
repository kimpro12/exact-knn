#pragma once
// Benchmark for the resident/batched extension (knn_resident.hpp): X stays on the GPU and
// Q queries are answered per call. Separate CSV from the spec suite.
#include <cstdint>
#include <string>

namespace knn_bench {

struct ResidentOptions {
    int repeat = 5;
    int warmup = 1;
    std::string output = "bench/results_resident.csv";
    std::string queries = "1,10,100,1000";  // batch sizes Q
    std::uint64_t seed = 42;
};

int run_resident_suite(const ResidentOptions& opt);

}  // namespace knn_bench
