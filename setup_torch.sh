#!/bin/bash

# Setup script for PyTorch NIF

set -e

echo "Setting up PyTorch NIF..."

# Check if we're on macOS or Linux
OS=$(uname -s)
ARCH=$(uname -m)

# Create build directory
mkdir -p build

# Download and setup LibTorch
TORCH_VERSION="2.1.0"
if [ "$OS" = "Darwin" ]; then
    if [ "$ARCH" = "arm64" ]; then
        TORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-macos-arm64-${TORCH_VERSION}.zip"
    else
        TORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-macos-x86_64-${TORCH_VERSION}.zip"
    fi
elif [ "$OS" = "Linux" ]; then
    TORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-${TORCH_VERSION}%2Bcpu.zip"
else
    echo "Unsupported OS: $OS"
    exit 1
fi

# Download LibTorch if not exists
if [ ! -d "build/libtorch" ]; then
    echo "Downloading LibTorch..."
    cd build
    curl -L "$TORCH_URL" -o libtorch.zip
    unzip libtorch.zip
    rm libtorch.zip
    cd ..
fi

# Set environment variables
export TORCH_ROOT="$(pwd)/build/libtorch"
export CMAKE_PREFIX_PATH="$TORCH_ROOT:$CMAKE_PREFIX_PATH"

echo "PyTorch setup complete!"
echo "TORCH_ROOT=$TORCH_ROOT"
echo "Add this to your environment: export TORCH_ROOT=$TORCH_ROOT"
