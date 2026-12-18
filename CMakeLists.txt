cmake_minimum_required(VERSION 3.10)
project(FeedGuardCpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")

include_directories(${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)

find_package(OpenMP)
find_package(MPI)

# Shared library of engine code common to all three executables.
add_library(feedguard_core STATIC
    src/csv_io.cpp
    src/feature_extraction.cpp
    src/isolation_forest.cpp
    src/autoencoder.cpp
    src/scoring.cpp
)
if(OpenMP_CXX_FOUND)
    target_link_libraries(feedguard_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# --- Sequential baseline ---
add_executable(main_sequential apps/main_sequential.cpp)
target_link_libraries(main_sequential PRIVATE feedguard_core)

# --- OpenMP parallel version ---
add_executable(main_omp apps/main_omp.cpp)
target_link_libraries(main_omp PRIVATE feedguard_core)

# --- MPI parallel version (built only if an MPI toolchain is found) ---
if(MPI_CXX_FOUND)
    add_executable(main_mpi apps/main_mpi.cpp src/feature_extraction_mpi.cpp)
    target_link_libraries(main_mpi PRIVATE feedguard_core MPI::MPI_CXX)
else()
    message(WARNING "MPI not found -- main_mpi will not be built. Install an MPI toolchain (e.g. 'sudo apt install libopenmpi-dev openmpi-bin') to enable it.")
endif()
