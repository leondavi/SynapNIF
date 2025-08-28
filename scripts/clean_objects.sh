#!/bin/bash

# SynapNIF Object File Cleanup Script
# Moves .o and .d files from c_src to build directory

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
BUILD_OBJ_DIR="$PROJECT_ROOT/_build/default/lib/synapnif/obj"
C_SRC_DIR="$PROJECT_ROOT/c_src"

# Create build object directory if it doesn't exist
mkdir -p "$BUILD_OBJ_DIR"

echo "Cleaning up object files..."
echo "Moving .o and .d files from $C_SRC_DIR to $BUILD_OBJ_DIR"

# Move object files if they exist
if ls "$C_SRC_DIR"/*.o 1> /dev/null 2>&1; then
    mv "$C_SRC_DIR"/*.o "$BUILD_OBJ_DIR/"
    echo "Moved .o files to build directory"
fi

# Move dependency files if they exist
if ls "$C_SRC_DIR"/*.d 1> /dev/null 2>&1; then
    mv "$C_SRC_DIR"/*.d "$BUILD_OBJ_DIR/"
    echo "Moved .d files to build directory"
fi

echo "Object file cleanup completed"
