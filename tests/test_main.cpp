// CTest entry point; the suite itself lives in test_correctness.cpp (shared with --verify).
#include <cstdlib>

#include "test_correctness.hpp"

int main() { return knn_tests::run_correctness_suite(42) == 0 ? EXIT_SUCCESS : EXIT_FAILURE; }
