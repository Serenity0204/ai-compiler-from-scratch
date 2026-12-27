cmake_minimum_required(VERSION 3.16)
project(tinynpu CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

option(TNPU_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)
if(TNPU_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

# Everything needed to RUN a compiled program. Knows nothing about graphs or passes.
add_library(tnpu_runtime
  src/ir/tensor.cpp
  src/frontend/dataset.cpp
  src/interpreter/host_kernels.cpp
  src/hardware/isa.cpp
  src/hardware/simulator.cpp
  src/quantize/softmax_i8.cpp
  src/quantize/layer_norm_i8.cpp
  src/runtime/program.cpp
  src/runtime/runtime.cpp
)
target_include_directories(tnpu_runtime PUBLIC src)
find_package(Threads REQUIRED)  # large models are simulated on all CPU cores
target_link_libraries(tnpu_runtime PUBLIC Threads::Threads)

# Everything needed to COMPILE a model: all other files.
file(GLOB_RECURSE compiler_sources CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
get_target_property(runtime_sources tnpu_runtime SOURCES)
list(TRANSFORM runtime_sources PREPEND ${CMAKE_SOURCE_DIR}/)
list(REMOVE_ITEM compiler_sources ${runtime_sources})
add_library(tnpu_compiler ${compiler_sources})
target_link_libraries(tnpu_compiler PUBLIC tnpu_runtime)

add_executable(tnc apps/tnc.cpp)
target_link_libraries(tnc tnpu_compiler)
add_executable(tnrun apps/tnrun.cpp)
target_link_libraries(tnrun tnpu_runtime)
add_executable(tngpt apps/tngpt.cpp)
target_link_libraries(tngpt tnpu_compiler)

enable_testing()
file(GLOB tests CONFIGURE_DEPENDS tests/test_*.cpp)
foreach(path ${tests})
  get_filename_component(t ${path} NAME_WE)
  add_executable(${t} ${path})
  target_include_directories(${t} PRIVATE tests)
  target_link_libraries(${t} tnpu_compiler)
  add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

# Random models, in shards that ctest can run in parallel.
foreach(first 0 50 100 150)
  math(EXPR last "${first} + 50")
  add_test(NAME random_models_${first} COMMAND test_end_to_end ${first} ${last} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

# The three programs.
add_test(NAME tnc COMMAND tnc models/cnn.tgraph -o ${CMAKE_BINARY_DIR}/cnn.tnpu WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME tnrun COMMAND tnrun ${CMAKE_BINARY_DIR}/cnn.tnpu --profile WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(tnrun PROPERTIES DEPENDS tnc)
add_test(NAME tngpt COMMAND tngpt --tokens 40 --profile "ROMEO:" WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
