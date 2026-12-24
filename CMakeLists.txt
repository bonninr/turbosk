cmake_minimum_required(VERSION 3.20)
project(turbosk LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 COMPONENTS Interpreter Development.Module NumPy REQUIRED)
if(NOT pybind11_DIR)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(pybind11 CONFIG REQUIRED)

find_package(Threads REQUIRED)
pybind11_add_module(_core csrc/module.cpp csrc/transforms.cpp csrc/categories.cpp csrc/models.cpp csrc/order.cpp csrc/tables.cpp csrc/trees.cpp
                    csrc/pool.cpp csrc/loops.cpp)
target_link_libraries(_core PRIVATE Python::NumPy Threads::Threads)
target_compile_definitions(_core PRIVATE NPY_NO_DEPRECATED_API=NPY_2_0_API_VERSION)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  target_sources(_core PRIVATE csrc/loops_avx2.cpp csrc/loops_sse4.cpp)
  target_compile_definitions(_core PRIVATE TURBOSK_AVX2 TURBOSK_SSE4)
  if(MSVC)  # it has the intrinsics of SSE4 at hand without an option
    set_source_files_properties(csrc/loops_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(csrc/loops_sse4.cpp PROPERTIES COMPILE_DEFINITIONS "__SSE4_1__")
  else()
    set_source_files_properties(csrc/loops_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mbmi;-mbmi2;-mpopcnt")
    set_source_files_properties(csrc/loops_sse4.cpp PROPERTIES COMPILE_OPTIONS "-msse4.2;-mssse3;-mpopcnt")
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  target_sources(_core PRIVATE csrc/loops_neon.cpp)
  target_compile_definitions(_core PRIVATE TURBOSK_NEON_LOOPS)
endif()
if(MSVC)
  target_compile_options(_core PRIVATE /W4 /wd4127)
else()
  # a * b + c rounds twice, as in numpy. Checked copies of a few bytes are calls,
  # which some distributions ask for: they take most of the time of a loop.
  target_compile_options(_core PRIVATE -Wall -Wextra -ffp-contract=off -U_FORTIFY_SOURCE)
endif()
install(TARGETS _core DESTINATION turbosk)
