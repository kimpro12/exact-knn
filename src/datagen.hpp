#pragma once
// Deterministic, platform-independent data generation (splitmix64), so V0/V1/V2 and every
// machine see bit-identical inputs for the same seed. Not part of the public API.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace knn {
namespace datagen {

class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

private:
    std::uint64_t state_;
};

// Uniform float32 in [-1, 1): 24 random mantissa bits, exactly representable.
inline std::vector<float> uniform(std::size_t count, std::uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<float> v(count);
    for (auto& x : v) {
        const float u = static_cast<float>(rng.next() >> 40) * (1.0f / 16777216.0f);
        x = 2.0f * u - 1.0f;
    }
    return v;
}

// Values from {-1, -0.5, 0, 0.5, 1}. Every squared difference is a multiple of 0.25 and every
// distance sum (D <= 2^20) is exact in float32, so CPU and GPU produce bit-identical distances
// regardless of FMA/summation order, with many exact ties: used for exact ID/order tests.
inline std::vector<float> grid(std::size_t count, std::uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<float> v(count);
    for (auto& x : v) x = 0.5f * static_cast<float>(static_cast<int>(rng.next() % 5) - 2);
    return v;
}

// Seeds for X and q of one dataset (q drawn from an independent stream).
inline std::uint64_t x_seed(std::uint64_t seed) { return seed * 2 + 1; }
inline std::uint64_t q_seed(std::uint64_t seed) { return seed * 2 + 2; }

}  // namespace datagen
}  // namespace knn
