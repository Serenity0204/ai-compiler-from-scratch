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

# Every chapter of the tutorial has its own folder in steps/. The library code of a step uses
# only earlier steps (tools/check_steps.py verifies this).

# Everything needed to RUN a compiled program. Knows nothing about graphs or passes.
add_library(tnpu_runtime
  steps/ch01_graph/tensor.cpp
  steps/ch02_import/dataset.cpp
  steps/ch03_interpreter/host_kernels.cpp
  steps/ch06_simulator/isa.cpp
  steps/ch06_simulator/simulator.cpp
  steps/ch12_runtime/program.cpp
  steps/ch12_runtime/runtime.cpp
  steps/ch18_nonlinear/softmax_i8.cpp
  steps/ch18_nonlinear/layer_norm_i8.cpp
)
target_include_directories(tnpu_runtime PUBLIC steps)
find_package(Threads REQUIRED)  # large models are simulated on all CPU cores, see chapter 21
target_link_libraries(tnpu_runtime PUBLIC Threads::Threads)

# Everything needed to COMPILE a model.
add_library(tnpu_compiler
  steps/ch01_graph/graph.cpp
  steps/ch02_import/importer.cpp
  steps/ch03_interpreter/interpreter.cpp
  steps/ch04_passes/passes.cpp
  steps/ch05_quantize/quantize.cpp
  steps/ch05_quantize/interpreter_int8.cpp
  steps/ch07_fusion/fusion.cpp
  steps/ch08_memory/memory_planner.cpp
  steps/ch09_tiling/tiling.cpp
  steps/ch10_codegen/codegen.cpp
  steps/ch10_codegen/dependencies.cpp
  steps/ch11_schedule/scheduler.cpp
  steps/ch13_mlir/mlir_export.cpp
  steps/ch14_compiler/compiler.cpp
  steps/ch15_transformer/tiny_gpt.cpp
  steps/ch16_attention/attention.cpp
  steps/ch16_attention/attention_kernels.cpp
  steps/ch18_nonlinear/nonlinear_kernels.cpp
  steps/ch19_mini_gpt/gpt_graph.cpp
  steps/ch19_mini_gpt/gpt_weights.cpp
  steps/ch19_mini_gpt/move_value_bias.cpp
  steps/ch19_mini_gpt/text_generator.cpp
  steps/ch19_mini_gpt/views.cpp
  steps/ch20_kv_cache/append.cpp
  steps/ch20_kv_cache/cached_gpt.cpp
  steps/ch21_gpt2/bpe.cpp
  steps/ch21_gpt2/nearest_dependencies.cpp
  steps/ch22_llm_quant/center_head.cpp
  steps/ch22_llm_quant/measure_ranges.cpp
  steps/ch22_llm_quant/perplexity.cpp
  steps/ch23_llm_performance/model_shape.cpp
  steps/common/svg.cpp
)
target_link_libraries(tnpu_compiler PUBLIC tnpu_runtime)

add_executable(tnc steps/ch14_compiler/tnc.cpp)
target_link_libraries(tnc tnpu_compiler)
add_executable(tnrun steps/ch12_runtime/tnrun.cpp)
target_link_libraries(tnrun tnpu_runtime)

enable_testing()

# The hardware chapters (24 and later) need Verilator, which translates SystemVerilog to C++.
# Everything else works without it.
if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)  # find_package may use VERILATOR_ROOT
endif()
option(TNPU_GATES "Test the logic gates that Yosys makes from the circuits, not the SystemVerilog" OFF)
find_package(verilator QUIET HINTS $ENV{VERILATOR_ROOT} /usr/share/verilator)
if(verilator_FOUND)
  add_library(tnpu_rtl STATIC)
  file(GLOB rtl_folders ${CMAKE_SOURCE_DIR}/steps/ch2[4-9]_* ${CMAKE_SOURCE_DIR}/steps/ch3*)
  set(search "")
  foreach(folder ${rtl_folders})
    list(APPEND search -y ${folder})  # a module that is used by another one is found by its name
  endforeach()

  find_program(YOSYS NAMES yowasp-yosys)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(YOSYS AND Python3_FOUND)
    set(synth ${CMAKE_COMMAND} -E env YOSYS=${YOSYS} ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/synth.py)
    add_test(NAME synthesis COMMAND ${synth})
  elseif(TNPU_GATES)
    message(FATAL_ERROR "TNPU_GATES needs Yosys: pip install yowasp-yosys")
  endif()

  # add_circuit(<folder> <module> [NAME name] [PARAMS A=1 B=2]) makes the C++ class V<name>.
  function(add_circuit folder module)
    cmake_parse_arguments(ARG "" "NAME" "PARAMS" ${ARGN})
    if(NOT ARG_NAME)
      set(ARG_NAME ${module})
    endif()
    set(source ${CMAKE_SOURCE_DIR}/steps/${folder}/${module}.sv)
    set(options -Wall ${search})
    foreach(p ${ARG_PARAMS})
      list(APPEND options -G${p})
    endforeach()
    add_test(NAME lint_${ARG_NAME} COMMAND ${VERILATOR_BIN} --lint-only ${options} --top-module ${module} ${source})
    if(TNPU_GATES)
      set(source ${CMAKE_BINARY_DIR}/gates/${ARG_NAME}.v)
      set(options -Wno-fatal -Wno-lint -Wno-style --trace-depth 1)  # record only the outside
      file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/gates)
      execute_process(COMMAND ${synth} ${module} ${ARG_PARAMS} --netlist ${source} RESULT_VARIABLE failed)
      if(failed)
        message(FATAL_ERROR "synthesis of ${module} failed")
      endif()
    endif()
    verilate(tnpu_rtl SOURCES ${source} TOP_MODULE ${module} PREFIX V${ARG_NAME} TRACE
             VERILATOR_ARGS ${options})
  endfunction()

  add_circuit(ch24_rtl_basics relu)
  add_circuit(ch24_rtl_basics counter)
  add_circuit(ch24_rtl_basics swap)
  add_circuit(ch24_rtl_basics stream_fifo)
  add_circuit(ch24_rtl_basics requantize)
  add_circuit(ch25_systolic pe)
  add_circuit(ch25_systolic systolic_array)
  add_circuit(ch25_systolic systolic_array NAME array2x2 PARAMS ROWS=2 COLS=2)
  add_circuit(ch25_systolic systolic_array NAME array4x4 PARAMS ROWS=4 COLS=4)
  add_circuit(ch25_systolic systolic_array NAME array3x5 PARAMS ROWS=3 COLS=5)

  target_link_libraries(tnpu_rtl PUBLIC tnpu_compiler)
  target_compile_options(tnpu_rtl PRIVATE -w)  # generated code: its style is not our business
  get_target_property(generated tnpu_rtl INTERFACE_INCLUDE_DIRECTORIES)
  set_target_properties(tnpu_rtl PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${generated}")
else()
  message(STATUS "Verilator not found: the hardware chapters (24 and later) are left out")
endif()

# One runnable demo per step, named after its folder. Each one doubles as a smoke test.
file(GLOB demos CONFIGURE_DEPENDS steps/*/demo.cpp)
foreach(path ${demos})
  get_filename_component(folder ${path} DIRECTORY)
  get_filename_component(demo ${folder} NAME)
  file(GLOB circuits ${folder}/*.sv)
  if(circuits AND NOT verilator_FOUND)
    continue()
  endif()
  add_executable(${demo} ${path})
  target_link_libraries(${demo} $<IF:$<BOOL:${circuits}>,tnpu_rtl,tnpu_compiler>)
  add_test(NAME ${demo} COMMAND ${demo} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(${demo} PROPERTIES ENVIRONMENT TNPU_SKIP_GPT2=1)
endforeach()

# One test program per module.
file(GLOB tests CONFIGURE_DEPENDS tests/test_*.cpp)
foreach(path ${tests})
  get_filename_component(t ${path} NAME_WE)
  set(library tnpu_compiler)
  if(t MATCHES "^test_rtl")
    if(NOT verilator_FOUND)
      continue()
    endif()
    set(library tnpu_rtl)
  endif()
  add_executable(${t} ${path})
  target_link_libraries(${t} ${library})
  add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

# Random models, in shards that ctest can run in parallel.
foreach(first 0 50 100 150)
  math(EXPR last "${first} + 50")
  add_test(NAME random_models_${first} COMMAND test_end_to_end ${first} ${last}
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()
