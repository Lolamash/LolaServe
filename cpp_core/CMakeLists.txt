# Core C++17 static library (shared between GoogleTest and pybind11 module)
add_library(lolaserve_core STATIC
    src/block_manager.cpp
    src/radix_cache.cpp
    src/scheduler.cpp
)

set_target_properties(lolaserve_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(lolaserve_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(lolaserve_core PRIVATE lolaserve_warnings)

# --- GoogleTest Unit Tests ---
if(LOLASERVE_BUILD_TESTS)
    include(CTest)
    enable_testing()

    find_package(GTest QUIET)
    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(lolaserve_tests
        tests/test_block_manager.cpp
        tests/test_radix_cache.cpp
        tests/test_scheduler.cpp
    )
    target_link_libraries(lolaserve_tests PRIVATE
        lolaserve_core
        lolaserve_warnings
        GTest::gtest_main
    )

    include(GoogleTest)
    gtest_discover_tests(lolaserve_tests)
endif()

# --- pybind11 Python Extension (populated in Step 2.4 / Step 3) ---
if(LOLASERVE_BUILD_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bindings/pybind_module.cpp")
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
        find_package(pybind11 CONFIG REQUIRED)
    endif()

    pybind11_add_module(_lolaserve_core bindings/pybind_module.cpp)
    target_link_libraries(_lolaserve_core PRIVATE lolaserve_core lolaserve_warnings)
    set_target_properties(_lolaserve_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/lolaserve"
    )
endif()
