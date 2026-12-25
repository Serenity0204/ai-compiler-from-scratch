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

# The library grows chapter by chapter.
add_library(tnpu
  src/tensor.cpp            # ch01
  src/graph.cpp             # ch01
)
target_include_directories(tnpu PUBLIC include)

enable_testing()

# One runnable demo per chapter: build/ch01_graph, ...
foreach(demo ch01_graph)
  add_executable(${demo} examples/${demo}.cpp)
  target_link_libraries(${demo} tnpu)
endforeach()

# One test program per module.
foreach(t test_graph)
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} tnpu)
  add_test(NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()
