#!/bin/bash

# Setup script for ONNX Runtime NIF

set -e

echo "Setting up ONNX Runtime NIF..."

# Check if we're on macOS or Linux
OS=$(uname -s)
ARCH=$(uname -m)

# Create build directory
mkdir -p build

# Download and setup ONNX Runtime
ONNX_VERSION="1.16.3"
if [ "$OS" = "Darwin" ]; then
    if [ "$ARCH" = "arm64" ]; then
        ONNX_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-osx-arm64-${ONNX_VERSION}.tgz"
        ONNX_DIR="onnxruntime-osx-arm64-${ONNX_VERSION}"
    else
        ONNX_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-osx-x86_64-${ONNX_VERSION}.tgz"
        ONNX_DIR="onnxruntime-osx-x86_64-${ONNX_VERSION}"
    fi
elif [ "$OS" = "Linux" ]; then
    ONNX_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ONNX_VERSION}/onnxruntime-linux-x64-${ONNX_VERSION}.tgz"
    ONNX_DIR="onnxruntime-linux-x64-${ONNX_VERSION}"
else
    echo "Unsupported OS: $OS"
    exit 1
fi

# Download ONNX Runtime if not exists
if [ ! -d "build/onnxruntime" ]; then
    echo "Downloading ONNX Runtime..."
    cd build
    curl -L "$ONNX_URL" -o onnxruntime.tgz
    tar -xzf onnxruntime.tgz
    mv "$ONNX_DIR" onnxruntime
    rm onnxruntime.tgz
    cd ..
fi

# Set environment variables
export ONNX_ROOT="$(pwd)/build/onnxruntime"

echo "ONNX Runtime setup complete!"
echo "ONNX_ROOT=$ONNX_ROOT"
echo "Add this to your environment: export ONNX_ROOT=$ONNX_ROOT"
