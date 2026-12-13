add_library(vmc_core
  src/matrix.cpp src/linalg.cpp src/model_state.cpp src/pfaffian.cpp src/physics.cpp
  src/walker.cpp src/sampler.cpp src/streaming.cpp src/fixture_io.cpp src/model_factory.cpp
  src/size_law.cpp src/model_selection.cpp src/foundation.cpp src/bethe.cpp)
target_include_directories(vmc_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(vmc_core PUBLIC cxx_std_17)
find_package(LAPACK REQUIRED)
target_link_libraries(vmc_core PUBLIC ${LAPACK_LIBRARIES})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(vmc_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

set(VMC_MPI_AVAILABLE OFF)
if(VMC_ENABLE_MPI)
  find_package(MPI COMPONENTS CXX QUIET)
  if(MPI_CXX_FOUND)
    set(VMC_MPI_AVAILABLE ON)
    target_compile_definitions(vmc_core PUBLIC VMC_HAVE_MPI=1)
    target_link_libraries(vmc_core PUBLIC MPI::MPI_CXX)
    message(STATUS "MPI backend enabled")
  elseif(VMC_REQUIRE_MPI)
    message(FATAL_ERROR "VMC_REQUIRE_MPI=ON but MPI C++ was not found")
  else()
    message(WARNING "MPI C++ not found: building serial core. Install OpenMPI and reconfigure to enable MPI targets.")
  endif()
endif()

add_executable(vmc_fixture_eval apps/vmc_fixture_eval.cpp)
target_link_libraries(vmc_fixture_eval PRIVATE vmc_core)

add_executable(vmc_run apps/vmc_run.cpp)
target_link_libraries(vmc_run PRIVATE vmc_core)

add_executable(vmc_model_eval apps/vmc_model_eval.cpp)
target_link_libraries(vmc_model_eval PRIVATE vmc_core)

add_executable(vmc_test_streaming tests/test_streaming.cpp)
target_link_libraries(vmc_test_streaming PRIVATE vmc_core)
add_test(NAME cpp_streaming COMMAND vmc_test_streaming)

add_executable(vmc_test_model_factory tests/test_model_factory.cpp)
target_link_libraries(vmc_test_model_factory PRIVATE vmc_core)
add_test(NAME cpp_model_factory COMMAND vmc_test_model_factory
  ${CMAKE_CURRENT_SOURCE_DIR}/golden/chain_L8.fixture
  ${CMAKE_CURRENT_SOURCE_DIR}/golden/square_L4.fixture
  ${CMAKE_CURRENT_SOURCE_DIR}/golden/triangular_L2.fixture)

add_test(NAME cpp_run_evaluate_smoke COMMAND vmc_run evaluate chain
  --L 8 --params 0.12,-0.25,-0.05 --nsamp 20 --therm-sweeps 2
  --stride-sweeps 1 --npairs all --blocks 2 --seed 11)
add_test(NAME cpp_run_optimize_smoke COMMAND vmc_run optimize chain
  --L 8 --params 0.12,-0.25,-0.05 --niter 1 --nsamp 20
  --initial-therm-sweeps 2 --retherm-sweeps 1 --stride-sweeps 1
  --out ${CMAKE_CURRENT_BINARY_DIR}/opt_smoke)


add_executable(vmc_test_size_law tests/test_size_law.cpp)
target_link_libraries(vmc_test_size_law PRIVATE vmc_core)
add_test(NAME cpp_size_law_model_selection COMMAND vmc_test_size_law)

add_test(NAME cpp_foundation_orthonormal_smoke COMMAND vmc_run foundation-optimize chain
  --sizes 8,12 --bases 1,invL --coeff 0.1,0\;-0.2,0\;-0.03,0
  --train-mask 1,1\;1,0\;1,0 --basis-transform orthonormal --niter 1 --nsamp 8
  --initial-therm-sweeps 1 --retherm-sweeps 1 --stride-sweeps 1
  --train-val-nsamp 8 --train-val-therm-sweeps 1 --train-val-seeds 11
  --out ${CMAKE_CURRENT_BINARY_DIR}/foundation_orth_smoke)

add_test(NAME cpp_model_select_dry_run COMMAND vmc_run model-select chain
  --train-sizes 8,12 --val-sizes 16 --init-params 0.1,-0.2,-0.03
  --mode parameter-wise-stepwise --basis-library 1,invL,logL_over_L --dry-run)

add_test(NAME cpp_model_select_smoke COMMAND vmc_run model-select chain
  --train-sizes 8,12 --val-sizes 16 --init-params 0.1,-0.2,-0.03
  --mode parameter-wise-stepwise --basis-library 1,invL --max-forward-steps 0
  --basis-transform orthonormal --niter 1 --base-niter 1 --nsamp 6
  --initial-therm-sweeps 1 --retherm-sweeps 1 --stride-sweeps 1
  --train-val-nsamp 6 --train-val-therm-sweeps 1 --train-val-seeds 11
  --val-nsamp 6 --val-therm-sweeps 1 --val-seeds 13
  --out ${CMAKE_CURRENT_BINARY_DIR}/model_select_smoke)

if(VMC_MPI_AVAILABLE)
  add_executable(vmc_mpi_fixture apps/vmc_mpi_fixture.cpp)
  target_link_libraries(vmc_mpi_fixture PRIVATE vmc_core MPI::MPI_CXX)
endif()

if(VMC_BUILD_CROSS_LANGUAGE_TESTS)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME cross_language_golden
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test_cpp_golden.py --exe $<TARGET_FILE:vmc_fixture_eval>)
  set_tests_properties(cross_language_golden PROPERTIES ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}")
  add_test(NAME cross_language_observables
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tests/test_cpp_observables.py --exe $<TARGET_FILE:vmc_model_eval>)
  set_tests_properties(cross_language_observables PROPERTIES ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}")
endif()

add_test(NAME cpp_foundation_square_smoke COMMAND vmc_run foundation-optimize square
  --sizes 4,6 --bases 1,invL --coeff 0.8,0\;0.01,0\;-0.01,0
  --train-mask 1,1\;1,0\;1,0 --basis-transform orthonormal --niter 1 --nsamp 6
  --initial-therm-sweeps 1 --retherm-sweeps 1 --stride-sweeps 1
  --train-val-nsamp 6 --train-val-therm-sweeps 1 --train-val-seeds 11
  --out ${CMAKE_CURRENT_BINARY_DIR}/foundation_square_smoke)

add_test(NAME cpp_foundation_triangular_smoke COMMAND vmc_run foundation-optimize triangular
  --sizes 2,4 --bases 1,invL --coeff 0.8,0\;0.01,0\;-0.01,0\;-0.01,0\;0.01,0
  --train-mask 1,1\;1,0\;1,0\;1,0\;1,0 --basis-transform orthonormal --niter 1 --nsamp 4
  --initial-therm-sweeps 1 --retherm-sweeps 1 --stride-sweeps 1
  --train-val-nsamp 4 --train-val-therm-sweeps 1 --train-val-seeds 11
  --out ${CMAKE_CURRENT_BINARY_DIR}/foundation_triangular_smoke)

add_test(NAME cpp_prescreen_square_smoke COMMAND vmc_run prescreen-af square
  --train-sizes 4,6 --params-template 1.0,0.01,-0.01 --candidates 0.5,1.0,1.5
  --seeds 11 --nsamp 4 --therm-sweeps 1 --stride-sweeps 1
  --out ${CMAKE_CURRENT_BINARY_DIR}/prescreen_square_smoke)

add_test(NAME cpp_bethe_reference_smoke COMMAND vmc_run bethe-reference chain
  --L-min 8 --L-max 12 --step 4 --out ${CMAKE_CURRENT_BINARY_DIR}/bethe_reference_smoke.csv)
