#!/bin/bash

# Build script for SynapNIF using Rebar3

set -e

echo "Building SynapNIF with Rebar3..."

# Check if rebar3 is installed
if ! command -v rebar3 &> /dev/null; then
    echo "Error: rebar3 is not installed."
    echo "Please install rebar3 first:"
    echo "  curl -o rebar3 https://s3.amazonaws.com/rebar3/rebar3"
    echo "  chmod +x rebar3"
    echo "  sudo mv rebar3 /usr/local/bin/"
    exit 1
fi

# Check if we have the required dependencies
if [ ! -d "build/libtorch" ] && [ ! -d "build/onnxruntime" ]; then
    echo "Error: Neither PyTorch nor ONNX Runtime found."
    echo "Please run setup_torch.sh and/or setup_onnx.sh first."
    exit 1
fi

# Set environment variables if libraries exist
export CXXFLAGS="-std=c++17 -fPIC -O2 -Wall -Wextra -Iinclude"
export LDFLAGS="-shared"

if [ -d "build/libtorch" ]; then
    export TORCH_ROOT="$(pwd)/build/libtorch"
    echo "TORCH_ROOT set to: $TORCH_ROOT"
    export CXXFLAGS="$CXXFLAGS -DHAVE_TORCH -I\"$TORCH_ROOT/include\" -I\"$TORCH_ROOT/include/torch/csrc/api/include\""
    export LDFLAGS="$LDFLAGS -L\"$TORCH_ROOT/lib\" -ltorch -ltorch_cpu -lc10"
    if [[ "$OSTYPE" == "darwin"* ]]; then
        export LDFLAGS="$LDFLAGS -Wl,-rpath,\"$TORCH_ROOT/lib\""
    else
        export LDFLAGS="$LDFLAGS -Wl,-rpath=\"$TORCH_ROOT/lib\""
    fi
fi

if [ -d "build/onnxruntime" ]; then
    export ONNX_ROOT="$(pwd)/build/onnxruntime"
    echo "ONNX_ROOT set to: $ONNX_ROOT"
    export CXXFLAGS="$CXXFLAGS -DHAVE_ONNX -I\"$ONNX_ROOT/include\""
    export LDFLAGS="$LDFLAGS -L\"$ONNX_ROOT/lib\" -lonnxruntime"
    if [[ "$OSTYPE" == "darwin"* ]]; then
        export LDFLAGS="$LDFLAGS -Wl,-rpath,\"$ONNX_ROOT/lib\""
    else
        export LDFLAGS="$LDFLAGS -Wl,-rpath=\"$ONNX_ROOT/lib\""
    fi
fi

echo "CXXFLAGS: $CXXFLAGS"
echo "LDFLAGS: $LDFLAGS"

# Clean previous build
echo "Cleaning previous build..."
rebar3 clean

# Compile the project
echo "Compiling with rebar3..."
rebar3 compile

echo "Build complete!"
echo "NIF library created in: _build/default/lib/synapnif/priv/synapnif.so"

# Copy to priv directory for convenience
mkdir -p priv
cp _build/default/lib/synapnif/priv/synapnif.so priv/
echo "NIF library copied to: priv/synapnif.so"
