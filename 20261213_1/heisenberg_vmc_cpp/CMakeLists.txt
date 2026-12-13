cmake_minimum_required(VERSION 3.20)
project(heisenberg_vmc_backend LANGUAGES CXX)

enable_testing()
option(VMC_ENABLE_MPI "Build MPI streaming backend when MPI is available" ON)
option(VMC_REQUIRE_MPI "Fail configuration if MPI was requested but unavailable" OFF)
option(VMC_BUILD_CROSS_LANGUAGE_TESTS "Enable Python<->C++ golden tests" ON)
add_subdirectory(cpp)
