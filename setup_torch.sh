#!/bin/bash

# Setup script for PyTorch NIF

set -e

echo "Setting up PyTorch NIF..."

# Check if we're on macOS or Linux
OS=$(uname -s)
ARCH=$(uname -m)

# Create build directory
mkdir -p _build/deps

# Download and setup LibTorch
TORCH_VERSION="2.2.2"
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
if [ ! -d "_build/deps/libtorch" ]; then
    echo "Downloading LibTorch..."
    echo "URL: $TORCH_URL"
    cd _build/deps
    
    # Remove any existing corrupted download
    rm -f libtorch.zip
    
    # Download with better error handling
    if curl -L -f "$TORCH_URL" -o libtorch.zip; then
        echo "Download completed successfully"
        
        # Verify it's actually a zip file
        if file libtorch.zip | grep -q "Zip archive"; then
            echo "Extracting LibTorch..."
            unzip libtorch.zip
            rm libtorch.zip
            echo "LibTorch extracted successfully"
        else
            echo "Error: Downloaded file is not a valid zip archive"
            echo "File type: $(file libtorch.zip)"
            echo "File content:"
            head -5 libtorch.zip
            rm libtorch.zip
            exit 1
        fi
    else
        echo "Error: Failed to download LibTorch from $TORCH_URL"
        echo "Please check your internet connection and try again"
        exit 1
    fi
    cd ../..
fi

# Set environment variables
export TORCH_ROOT="$(pwd)/_build/deps/libtorch"
export CMAKE_PREFIX_PATH="$TORCH_ROOT:$CMAKE_PREFIX_PATH"

echo "PyTorch setup complete!"
echo "TORCH_ROOT=$TORCH_ROOT"
echo "Add this to your environment: export TORCH_ROOT=$TORCH_ROOT"
