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
if [ ! -d "_build/deps/libtorch" ]; then
    echo "Error: PyTorch LibTorch not found in _build/deps/libtorch."
    echo "Please run the setup script or download LibTorch first."
    exit 1
fi

echo "Found LibTorch in: _build/deps/libtorch"

# Check for OpenMP library and copy if needed
if [ ! -f "_build/deps/libtorch/lib/libomp.dylib" ] && [ -f "/opt/homebrew/Cellar/libomp/20.1.8/lib/libomp.dylib" ]; then
    echo "Copying OpenMP library to LibTorch directory..."
    cp "/opt/homebrew/Cellar/libomp/20.1.8/lib/libomp.dylib" "_build/deps/libtorch/lib/"
fi

# Clean previous build
echo "Cleaning previous build..."
rebar3 clean

# Compile the project with proper flags
echo "Compiling with rebar3..."
CXXFLAGS="-DUSE_PYTORCH" rebar3 compile

echo "Build complete!"

# Test if NIF can load
echo "Testing NIF loading..."
if erl -pa _build/default/lib/*/ebin -eval "synap_torch_nif:get_torch_version(), init:stop()." -noshell >/dev/null 2>&1; then
    echo "✓ PyTorch NIF loaded successfully"
else
    echo "✗ PyTorch NIF failed to load"
fi
