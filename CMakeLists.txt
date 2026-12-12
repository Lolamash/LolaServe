cmake_minimum_required(VERSION 3.18)
project(LolaServe VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LOLASERVE_BUILD_TESTS "Build C++ GoogleTest unit tests" ON)
option(LOLASERVE_BUILD_PYTHON "Build pybind11 Python extension module" ON)
option(LOLASERVE_ENABLE_ASAN "Enable AddressSanitizer & UndefinedBehaviorSanitizer (Linux/macOS)" OFF)

# Common compiler warnings
add_library(lolaserve_warnings INTERFACE)
if(MSVC)
    target_compile_options(lolaserve_warnings INTERFACE /W4 /permissive-)
else()
    target_compile_options(lolaserve_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

# Optional Sanitizer support (ideal for Ubuntu CI & memory leak checks)
if(LOLASERVE_ENABLE_ASAN AND NOT MSVC)
    message(STATUS "[LolaServe] Enabling ASan + UBSan")
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

if(LOLASERVE_BUILD_TESTS)
    include(CTest)
    enable_testing()
endif()

# Step 2 will populate cpp_core/CMakeLists.txt with:
# - lolaserve_core (static/shared C++17 library)
# - _lolaserve_core (pybind11 Python module)
# - lolaserve_tests (GoogleTest suite)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp_core/CMakeLists.txt")
    add_subdirectory(cpp_core)
else()
    message(STATUS "[LolaServe] Step 1 scaffold mode: cpp_core/CMakeLists.txt will be added in Step 2.")
endif()
