#pragma once
#include "vmc/model_state.hpp"
#include <cstdint>
#include <string>
#include <vector>
namespace vmc {
struct GoldenFixture { ModelState model; std::vector<std::int8_t> spins; int p=0,q=1; std::vector<CMatrix> dF; };
GoldenFixture read_golden_fixture(const std::string& path);
}
