cmake_minimum_required(VERSION 3.16)

project(synapnif)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(PkgConfig REQUIRED)

# Find Erlang
find_path(ERL_INTERFACE_INCLUDE_DIR erl_interface.h
    HINTS ${ERL_ROOT}/usr/include
    PATH_SUFFIXES erl_interface)

find_path(EI_INCLUDE_DIR ei.h
    HINTS ${ERL_ROOT}/usr/include
    PATH_SUFFIXES ei)

find_library(ERL_INTERFACE_LIB erl_interface
    HINTS ${ERL_ROOT}/usr/lib)

find_library(EI_LIB ei
    HINTS ${ERL_ROOT}/usr/lib)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${ERL_INTERFACE_INCLUDE_DIR}
    ${EI_INCLUDE_DIR}
)

# Source files
set(SOURCES
    c_src/synapnif_common.cpp
    c_src/torch_nif.cpp
    c_src/onnx_nif.cpp
)

# Create the NIF library
add_library(synapnif SHARED ${SOURCES})

# Set output directory
set_target_properties(synapnif PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/priv
)

# Link libraries
target_link_libraries(synapnif ${ERL_INTERFACE_LIB} ${EI_LIB})

# Platform-specific settings
if(APPLE)
    set_target_properties(synapnif PROPERTIES
        SUFFIX ".so"
        MACOSX_RPATH ON
    )
elseif(UNIX)
    set_target_properties(synapnif PROPERTIES
        SUFFIX ".so"
    )
endif()

# PyTorch configuration
if(DEFINED ENV{TORCH_ROOT})
    set(TORCH_ROOT $ENV{TORCH_ROOT})
    message(STATUS "Using TORCH_ROOT: ${TORCH_ROOT}")
    
    # Find PyTorch
    find_package(Torch REQUIRED PATHS ${TORCH_ROOT})
    
    if(Torch_FOUND)
        message(STATUS "Found PyTorch: ${TORCH_LIBRARIES}")
        target_link_libraries(synapnif ${TORCH_LIBRARIES})
        target_include_directories(synapnif PRIVATE ${TORCH_INCLUDE_DIRS})
        target_compile_definitions(synapnif PRIVATE HAVE_TORCH)
        
        # Set C++ flags required by PyTorch
        set_property(TARGET synapnif PROPERTY CXX_STANDARD 17)
        target_compile_options(synapnif PRIVATE ${TORCH_CXX_FLAGS})
    else()
        message(WARNING "PyTorch not found. PyTorch functionality will be disabled.")
    endif()
else()
    message(WARNING "TORCH_ROOT not set. Run scripts/setup_torch.sh first. PyTorch functionality will be disabled.")
endif()

# ONNX Runtime configuration
if(DEFINED ENV{ONNX_ROOT})
    set(ONNX_ROOT $ENV{ONNX_ROOT})
    message(STATUS "Using ONNX_ROOT: ${ONNX_ROOT}")
    
    # Find ONNX Runtime
    find_path(ONNX_INCLUDE_DIR onnxruntime_cxx_api.h
        PATHS ${ONNX_ROOT}/include)
    
    find_library(ONNX_LIB onnxruntime
        PATHS ${ONNX_ROOT}/lib)
    
    if(ONNX_INCLUDE_DIR AND ONNX_LIB)
        message(STATUS "Found ONNX Runtime: ${ONNX_LIB}")
        target_include_directories(synapnif PRIVATE ${ONNX_INCLUDE_DIR})
        target_link_libraries(synapnif ${ONNX_LIB})
        target_compile_definitions(synapnif PRIVATE HAVE_ONNX)
    else()
        message(WARNING "ONNX Runtime not found. ONNX functionality will be disabled.")
    endif()
else()
    message(WARNING "ONNX_ROOT not set. Run scripts/setup_onnx.sh first. ONNX functionality will be disabled.")
endif()

# Compiler-specific options
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "GNU")
    target_compile_options(synapnif PRIVATE -Wall -Wextra -O2)
endif()
