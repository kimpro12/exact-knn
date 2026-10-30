#pragma once
// Independent correctness suite shared by `knn_bench --verify` and the CTest target.
#include <cstdint>

namespace knn_tests {

// Runs every mandatory test (T00-T13 + GPU distance checks). Prints one PASS/FAIL/SKIP line per
// case. Returns the number of FAILs (0 = success).
int run_correctness_suite(std::uint64_t seed);

}  // namespace knn_tests
