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
  src/tensor.cpp            # ch01
  src/dataset.cpp           # ch02
  src/host_kernels.cpp      # ch05
  src/isa.cpp               # ch06
  src/simulator.cpp         # ch06
  src/program.cpp           # ch10
  src/runtime.cpp           # ch12
)
target_include_directories(tnpu_runtime PUBLIC include)

# Everything needed to COMPILE a model.
add_library(tnpu_compiler
  src/graph.cpp             # ch01
  src/importer.cpp          # ch02
  src/interpreter.cpp       # ch03
  src/passes.cpp            # ch04
  src/quantize.cpp          # ch05
  src/interpreter_int8.cpp  # ch05
  src/fusion.cpp            # ch07
  src/memory_planner.cpp    # ch08
  src/tiling.cpp            # ch09
  src/codegen.cpp           # ch10
  src/scheduler.cpp         # ch11
  src/compiler.cpp          # ch12
  src/mlir_export.cpp       # ch13
  src/svg.cpp               # pictures
)
target_link_libraries(tnpu_compiler PUBLIC tnpu_runtime)

add_executable(tnc apps/tnc.cpp)
target_link_libraries(tnc tnpu_compiler)
add_executable(tnrun apps/tnrun.cpp)
target_link_libraries(tnrun tnpu_runtime)

enable_testing()

# One runnable demo per chapter (examples/chNN_*.cpp). Each one doubles as a smoke test.
file(GLOB demos CONFIGURE_DEPENDS examples/*.cpp)
foreach(path ${demos})
  get_filename_component(demo ${path} NAME_WE)
  add_executable(${demo} ${path})
  target_link_libraries(${demo} tnpu_compiler)
  add_test(NAME ${demo} COMMAND ${demo} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

# One test program per module.
file(GLOB tests CONFIGURE_DEPENDS tests/test_*.cpp)
foreach(path ${tests})
  get_filename_component(t ${path} NAME_WE)
  add_executable(${t} ${path})
  target_link_libraries(${t} tnpu_compiler)
  add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

# Random models, in shards that ctest can run in parallel.
foreach(first 0 50 100 150)
  math(EXPR last "${first} + 50")
  add_test(NAME random_models_${first} COMMAND test_end_to_end ${first} ${last}
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()
