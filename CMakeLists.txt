cmake_minimum_required(VERSION 3.20)
project(numkit_ops VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(NUMKIT_WITH_SIMD "Enable Google Highway SIMD acceleration" ON)
option(NUMKIT_WITH_THREADS "Enable multi-threaded parallel execution" ON)

include(FetchContent)

# Dependency: numkit/value
if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        message(STATUS "Using local numkit/value from ${CMAKE_CURRENT_SOURCE_DIR}/../value")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/numkit_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

# Google Highway (SIMD & cache control)
FetchContent_Declare(
    highway
    GIT_REPOSITORY https://github.com/google/highway.git
    GIT_TAG 1.2.0
    GIT_SHALLOW TRUE
)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
set(HWY_ENABLE_CONTRIB ON CACHE BOOL "" FORCE)
set(_numkit_saved_warn_deprecated "${CMAKE_WARN_DEPRECATED}")
set(CMAKE_WARN_DEPRECATED OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(highway)
if(DEFINED _numkit_saved_warn_deprecated AND NOT "${_numkit_saved_warn_deprecated}" STREQUAL "")
    set(CMAKE_WARN_DEPRECATED "${_numkit_saved_warn_deprecated}" CACHE BOOL "" FORCE)
endif()

# Standalone keelcpp libraries (random, linalg, vmath)
foreach(_keel_pair
    "KEEL:keel"
    "KEEL_RANDOM:random"
    "KEEL_LINALG:linalg"
    "KEEL_VMATH:vmath"
)
    string(REPLACE ":" ";" _keel_parts "${_keel_pair}")
    list(GET _keel_parts 0 _keel_var)
    list(GET _keel_parts 1 _keel_dir)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_${_keel_var})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/${_keel_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_keel_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/${_keel_dir}"
                CACHE PATH "")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/${_keel_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_keel_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/${_keel_dir}"
                CACHE PATH "")
        endif()
    endif()
endforeach()

# Standalone stemcpp libraries (specfun, geom, interp, quad, poly, stats)
foreach(_stem_pair
    "STEM_SPECFUN:specfun"
    "STEM_GEOM:geom"
    "STEM_INTERP:interp"
    "STEM_QUAD:quad"
    "STEM_POLY:poly"
    "STEM_STATS:stats"
)
    string(REPLACE ":" ";" _stem_parts "${_stem_pair}")
    list(GET _stem_parts 0 _stem_var)
    list(GET _stem_parts 1 _stem_dir)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_${_stem_var})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/${_stem_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_stem_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/${_stem_dir}"
                CACHE PATH "")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/${_stem_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_stem_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/${_stem_dir}"
                CACHE PATH "")
        endif()
    endif()
endforeach()

set(KEEL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_RANDOM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_LINALG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_VMATH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_LINALG_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
set(KEEL_LINALG_WITH_THREADS ${NUMKIT_WITH_THREADS} CACHE BOOL "" FORCE)
set(KEEL_VMATH_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
set(KEEL_VMATH_WITH_THREADS ${NUMKIT_WITH_THREADS} CACHE BOOL "" FORCE)
set(STEM_POLY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_STATS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_SPECFUN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_SPECFUN_WITH_HIGHWAY ${NUMKIT_WITH_SIMD} CACHE BOOL "" FORCE)
set(STEM_SPECFUN_WITH_THREADS ${NUMKIT_WITH_THREADS} CACHE BOOL "" FORCE)
set(STEM_GEOM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_INTERP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_QUAD_BUILD_TESTS OFF CACHE BOOL "" FORCE)

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        2a47a391be8a449d9d0e3ddfe495a0fdfd7be37b
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::random)
    find_package(keel_random QUIET CONFIG)
    if(TARGET keel::keel_random AND NOT TARGET keel::random)
        add_library(keel::random ALIAS keel::keel_random)
    endif()
endif()
if(NOT TARGET keel::random)
    FetchContent_Declare(
        keel_random
        GIT_REPOSITORY https://github.com/keelcpp/random.git
        GIT_TAG        673ceff340d28326ac22392fcf129034411cde81
    )
    FetchContent_MakeAvailable(keel_random)
endif()

if(NOT TARGET keel::linalg)
    find_package(keel_linalg QUIET CONFIG)
    if(TARGET keel::keel_linalg AND NOT TARGET keel::linalg)
        add_library(keel::linalg ALIAS keel::keel_linalg)
    endif()
endif()
if(NOT TARGET keel::linalg)
    FetchContent_Declare(
        keel_linalg
        GIT_REPOSITORY https://github.com/keelcpp/linalg.git
        GIT_TAG        05b51415563cb4f8976b5959ddd6f218a2c1f554
    )
    FetchContent_MakeAvailable(keel_linalg)
endif()

if(NOT TARGET keel::vmath)
    find_package(keel_vmath QUIET CONFIG)
    if(TARGET keel::keel_vmath AND NOT TARGET keel::vmath)
        add_library(keel::vmath ALIAS keel::keel_vmath)
    endif()
endif()
if(NOT TARGET keel::vmath)
    set(KEEL_VMATH_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/vmath/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL_VMATH)
        set(FETCHCONTENT_SOURCE_DIR_KEEL_VMATH "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/vmath" CACHE PATH "Local keel_vmath checkout")
    endif()
    FetchContent_Declare(
        keel_vmath
        GIT_REPOSITORY https://github.com/keelcpp/vmath.git
        GIT_TAG        2598e00fab064562a31d0b5130c1c946cded181f
    )
    FetchContent_MakeAvailable(keel_vmath)
endif()

if(NOT TARGET stem::specfun)
    find_package(stem_specfun QUIET CONFIG)
    if(TARGET stem::stem_specfun AND NOT TARGET stem::specfun)
        add_library(stem::specfun ALIAS stem::stem_specfun)
    endif()
endif()
if(NOT TARGET stem::specfun)
    set(STEM_SPECFUN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/specfun/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_SPECFUN)
        set(FETCHCONTENT_SOURCE_DIR_STEM_SPECFUN "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/specfun" CACHE PATH "Local stem_specfun checkout")
    endif()
    FetchContent_Declare(
        stem_specfun
        GIT_REPOSITORY https://github.com/stemcpp/specfun.git
        GIT_TAG        c09606b5520125af3b6c417195054866c2cef30f
    )
    FetchContent_MakeAvailable(stem_specfun)
endif()

if(NOT TARGET stem::geom)
    find_package(stem_geom QUIET CONFIG)
    if(TARGET stem::stem_geom AND NOT TARGET stem::geom)
        add_library(stem::geom ALIAS stem::stem_geom)
    endif()
endif()
if(NOT TARGET stem::geom)
    set(STEM_GEOM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/geom/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_GEOM)
        set(FETCHCONTENT_SOURCE_DIR_STEM_GEOM "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/geom" CACHE PATH "Local stem_geom checkout")
    endif()
    FetchContent_Declare(
        stem_geom
        GIT_REPOSITORY https://github.com/stemcpp/geom.git
        GIT_TAG        64479fc992d0bca8114eddc8f05444d0d12d05f7
    )
    FetchContent_MakeAvailable(stem_geom)
endif()

if(NOT TARGET stem::interp)
    find_package(stem_interp QUIET CONFIG)
    if(TARGET stem::stem_interp AND NOT TARGET stem::interp)
        add_library(stem::interp ALIAS stem::stem_interp)
    endif()
endif()
if(NOT TARGET stem::interp)
    set(STEM_INTERP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/interp/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_INTERP)
        set(FETCHCONTENT_SOURCE_DIR_STEM_INTERP "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/interp" CACHE PATH "Local stem_interp checkout")
    endif()
    FetchContent_Declare(
        stem_interp
        GIT_REPOSITORY https://github.com/stemcpp/interp.git
        GIT_TAG        3cbbc691ae3f6a9b183e639829962e5549b617a6
    )
    FetchContent_MakeAvailable(stem_interp)
endif()

if(NOT TARGET stem::quad)
    find_package(stem_quad QUIET CONFIG)
    if(TARGET stem::stem_quad AND NOT TARGET stem::quad)
        add_library(stem::quad ALIAS stem::stem_quad)
    endif()
endif()
if(NOT TARGET stem::quad)
    set(STEM_QUAD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/quad/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_QUAD)
        set(FETCHCONTENT_SOURCE_DIR_STEM_QUAD "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/quad" CACHE PATH "Local stem_quad checkout")
    endif()
    FetchContent_Declare(
        stem_quad
        GIT_REPOSITORY https://github.com/stemcpp/quad.git
        GIT_TAG        4c6ffb5f6a4fbdcdfa8b7376c2d9c8f3eb49911f
    )
    FetchContent_MakeAvailable(stem_quad)
endif()

if(NOT TARGET stem::poly)
    find_package(stem_poly QUIET CONFIG)
    if(TARGET stem::stem_poly AND NOT TARGET stem::poly)
        add_library(stem::poly ALIAS stem::stem_poly)
    endif()
endif()
if(NOT TARGET stem::poly)
    set(STEM_POLY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/poly/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_POLY)
        set(FETCHCONTENT_SOURCE_DIR_STEM_POLY "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/poly" CACHE PATH "Local stem_poly checkout")
    endif()
    FetchContent_Declare(
        stem_poly
        GIT_REPOSITORY https://github.com/stemcpp/poly.git
        GIT_TAG        a25a8631130f75514b731cdcf2adf3181bdec183
    )
    FetchContent_MakeAvailable(stem_poly)
endif()

if(NOT TARGET stem::stats)
    find_package(stem_stats QUIET CONFIG)
    if(TARGET stem::stem_stats AND NOT TARGET stem::stats)
        add_library(stem::stats ALIAS stem::stem_stats)
    endif()
endif()
if(NOT TARGET stem::stats)
    set(STEM_STATS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/stats/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_STATS)
        set(FETCHCONTENT_SOURCE_DIR_STEM_STATS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/stats" CACHE PATH "Local stem_stats checkout")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/stats/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_STEM_STATS)
        set(FETCHCONTENT_SOURCE_DIR_STEM_STATS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/stats" CACHE PATH "Local stem_stats checkout")
    endif()
    FetchContent_Declare(
        stem_stats
        GIT_REPOSITORY https://github.com/stemcpp/stats.git
        GIT_TAG        fb489762bead320ccf76e8012f6cee5d50fe4be1
    )
    FetchContent_MakeAvailable(stem_stats)
endif()

set(NUMKIT_OPS_SOURCES
    src/rng/matlab_mt19937.cpp
    src/rng/rng.cpp
    src/kernels/kernels.cpp
    src/fused/fused_complex.cpp
    src/fused/fused_scalar.cpp
    src/fused/fused_vmath.cpp
)

if(NUMKIT_WITH_SIMD)
    list(APPEND NUMKIT_OPS_SOURCES
        src/kernels/binary_ops_highway.cpp
        src/kernels/compare_highway.cpp
        src/fused/fused_affine_clamp_highway.cpp
        src/fused/fused_affine_highway.cpp
        src/fused/fused_axpby_highway.cpp
        src/fused/fused_shift_scale_highway.cpp
        src/fused/fused_abs_highway.cpp
        src/fused/fused_sq_highway.cpp
        src/fused/fused_complex_dot_highway.cpp
        src/fused/fused_soft_threshold_highway.cpp
        src/fused/fused_stage3_highway.cpp
    )
else()
    list(APPEND NUMKIT_OPS_SOURCES
        src/kernels/binary_ops_portable.cpp
        src/kernels/compare_portable.cpp
        src/fused/fused_kernels_portable.cpp
    )
endif()

file(GLOB_RECURSE NUMKIT_COMPUTE_DOMAIN_SOURCES CONFIGURE_DEPENDS
    "src/builtin/*.cpp"
)
if(NOT NUMKIT_WITH_SIMD)
    list(FILTER NUMKIT_COMPUTE_DOMAIN_SOURCES EXCLUDE REGEX ".*_highway\\.cpp$")
else()
    list(FILTER NUMKIT_COMPUTE_DOMAIN_SOURCES EXCLUDE REGEX ".*_portable\\.cpp$")
endif()
list(APPEND NUMKIT_OPS_SOURCES ${NUMKIT_COMPUTE_DOMAIN_SOURCES})

add_library(numkit_ops STATIC ${NUMKIT_OPS_SOURCES})

add_library(numkit::ops ALIAS numkit_ops)

target_include_directories(numkit_ops
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels
        ${CMAKE_CURRENT_SOURCE_DIR}/include/numkit/builtin/detail
        ${CMAKE_CURRENT_SOURCE_DIR}/include/numkit/builtin/detail/datafun
        ${CMAKE_CURRENT_SOURCE_DIR}/include/numkit/builtin/detail/datatypes
        ${CMAKE_CURRENT_SOURCE_DIR}/include/numkit/builtin/detail/elfun
        ${CMAKE_CURRENT_SOURCE_DIR}/include/numkit/builtin/detail/elmat
        ${CMAKE_CURRENT_SOURCE_DIR}/include/numkit/builtin/detail/polyfun
)

target_link_libraries(numkit_ops
    PUBLIC numkit_value keel::random keel::linalg keel::vmath stem::specfun stem::geom stem::interp stem::quad stem::poly stem::stats
    PRIVATE hwy hwy_contrib
)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_ops PUBLIC NUMKIT_WITH_SIMD=1)
endif()

if(NUMKIT_WITH_THREADS)
    find_package(Threads REQUIRED)
    target_compile_definitions(numkit_ops PUBLIC NUMKIT_WITH_THREADS=1)
    target_link_libraries(numkit_ops PUBLIC Threads::Threads)
endif()

if(EMSCRIPTEN)
    target_compile_options(numkit_ops PRIVATE -fexceptions)
endif()

if(MSVC)
    target_compile_options(numkit_ops PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_ops PRIVATE -Wall -Wextra -fPIC)
endif()

include(GNUInstallDirs)
install(TARGETS numkit_ops
    EXPORT numkit_ops_targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

option(NUMKIT_OPS_BUILD_TESTS "Build numkit_ops unit tests" ON)
if(NUMKIT_OPS_BUILD_TESTS AND NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_executable(numkit_ops_test tests/cpp_api_test.cpp)
    target_link_libraries(numkit_ops_test PRIVATE numkit_ops GTest::gtest_main)
    if(NUMKIT_WITH_SIMD)
        target_link_libraries(numkit_ops_test PRIVATE hwy hwy_contrib)
    endif()
    if(MSVC)
        target_compile_options(numkit_ops_test PRIVATE /W4 /MP /bigobj)
    endif()
    add_test(NAME numkit_ops_test COMMAND numkit_ops_test)
endif()
