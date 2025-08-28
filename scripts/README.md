# SynapNIF Scripts

This directory contains build and setup scripts for the SynapNIF project.

## Build Scripts

### `build.sh`
Main build script for SynapNIF.

**Usage:**
```bash
./scripts/build.sh [command]
```

**Commands:**
- (no args): Compile the project
- `clean`: Clean build artifacts
- `help`: Show help information

**Example:**
```bash
./scripts/build.sh        # Build the project
./scripts/build.sh clean  # Clean build artifacts
```

### `clean_objects.sh`
Utility script to move object files (.o) and dependency files (.d) from the source directory to the build directory. This is automatically called by the rebar3 build process.

**Usage:**
```bash
./scripts/clean_objects.sh
```

## Setup Scripts

### `setup_torch.sh`
Downloads and sets up PyTorch LibTorch for C++ development.

**Usage:**
```bash
./scripts/setup_torch.sh
```

This script will:
- Download the appropriate LibTorch distribution for your platform
- Extract it to `_build/deps/libtorch`
- Display instructions for setting the `TORCH_ROOT` environment variable

**After running, set the environment variable:**
```bash
export TORCH_ROOT=$(pwd)/_build/deps/libtorch
```

### `setup_onnx.sh`
Downloads and sets up ONNX Runtime for C++ development.

**Usage:**
```bash
./scripts/setup_onnx.sh
```

This script will:
- Download the appropriate ONNX Runtime distribution for your platform
- Extract it to `_build/deps/onnxruntime`
- Display instructions for setting the `ONNX_ROOT` environment variable

**After running, set the environment variable:**
```bash
export ONNX_ROOT=$(pwd)/_build/deps/onnxruntime
```

## Data Scripts

### `download_mnist_data.sh`
Downloads MNIST dataset and model for examples.

**Usage:**
```bash
./scripts/download_mnist_data.sh
```

This script downloads:
- MNIST ONNX model from the ONNX Model Zoo
- Places it in `/tmp/synap_data/mnist/model/`

## Build Process

The typical build process is:

1. **First-time setup:**
   ```bash
   ./scripts/setup_torch.sh
   ./scripts/setup_onnx.sh
   export TORCH_ROOT=$(pwd)/_build/deps/libtorch
   export ONNX_ROOT=$(pwd)/_build/deps/onnxruntime
   ```

2. **Build the project:**
   ```bash
   ./scripts/build.sh
   ```

3. **Run examples:**
   ```bash
   ./examples.sh
   ```

## Object File Management

The build system automatically moves object files (.o) and dependency files (.d) from the source directory (`c_src/`) to the build directory (`_build/default/lib/synapnif/obj/`) to keep the source tree clean. This is handled by the `clean_objects.sh` script which is called automatically via rebar3 post-hooks.

## Notes

- All scripts should be run from the project root directory
- The scripts are designed to work on both macOS and Linux
- Environment variables (`TORCH_ROOT`, `ONNX_ROOT`) need to be set in your shell for the build to work properly
