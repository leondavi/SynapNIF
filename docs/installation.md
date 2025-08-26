# SynapNIF Installation Guide

## Prerequisites

### System Requirements

- **Operating System**: Linux (Ubuntu 18.04+, CentOS 7+), macOS (10.15+), Windows 10+
- **Erlang/OTP**: 24.0 or later
- **C++ Compiler**: GCC 7+ or Clang 10+ with C++14 support
- **Memory**: Minimum 8GB RAM (16GB+ recommended for large models)
- **GPU**: NVIDIA GPU with CUDA 11.0+ (optional but recommended)

### Dependencies

#### Erlang/OTP Installation

**Ubuntu/Debian:**
```bash
# Add Erlang Solutions repository
wget https://packages.erlang-solutions.com/erlang-solutions_2.0_all.deb
sudo dpkg -i erlang-solutions_2.0_all.deb
sudo apt-get update

# Install Erlang/OTP
sudo apt-get install erlang
```

**macOS:**
```bash
# Using Homebrew
brew install erlang

# Or using asdf
asdf plugin add erlang
asdf install erlang 25.0
asdf global erlang 25.0
```

**From Source:**
```bash
git clone https://github.com/erlang/otp.git
cd otp
git checkout maint-25
./configure --enable-dirty-schedulers
make
sudo make install
```

#### Rebar3 Build Tool

```bash
# Download and install rebar3
curl -O https://s3.amazonaws.com/rebar3/rebar3
chmod +x rebar3
sudo mv rebar3 /usr/local/bin/
```

## PyTorch Installation

### Option 1: LibTorch C++ (Recommended)

**Linux/macOS:**
```bash
# Download LibTorch
cd /opt
sudo wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.2.2%2Bcpu.zip
sudo unzip libtorch-cxx11-abi-shared-with-deps-2.2.2+cpu.zip

# For GPU support
sudo wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.2.2%2Bcu118.zip
sudo unzip libtorch-cxx11-abi-shared-with-deps-2.2.2+cu118.zip

# Set environment variables
export TORCH_ROOT=/opt/libtorch
export LD_LIBRARY_PATH=$TORCH_ROOT/lib:$LD_LIBRARY_PATH
```

**Windows:**
```powershell
# Download LibTorch for Windows
Invoke-WebRequest -Uri "https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.2.2%2Bcpu.zip" -OutFile "libtorch.zip"
Expand-Archive libtorch.zip -DestinationPath C:\libtorch

# Set environment variables
$env:TORCH_ROOT = "C:\libtorch"
$env:PATH += ";C:\libtorch\lib"
```

### Option 2: Build from Source

```bash
git clone --recursive https://github.com/pytorch/pytorch
cd pytorch
git checkout v2.2.2

# Set build options
export BUILD_TEST=0
export USE_CUDA=1  # Set to 0 for CPU-only build
export USE_CUDNN=1
export CMAKE_PREFIX_PATH=${CONDA_PREFIX:-"$(dirname $(which conda))/../"}

# Build PyTorch
python setup.py build
python setup.py install

# Build LibTorch
mkdir build && cd build
cmake -DBUILD_SHARED_LIBS:BOOL=ON -DCMAKE_BUILD_TYPE:STRING=Release -DPYTHON_EXECUTABLE:PATH=`which python3` ../
cmake --build . --target install
```

## ONNX Runtime Installation

### Option 1: Pre-built Binaries

**Linux:**
```bash
# Download ONNX Runtime
cd /opt
sudo wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-linux-x64-1.17.1.tgz
sudo tar -xzf onnxruntime-linux-x64-1.17.1.tgz
sudo mv onnxruntime-linux-x64-1.17.1 onnxruntime

# Set environment variables
export ONNX_ROOT=/opt/onnxruntime
export LD_LIBRARY_PATH=$ONNX_ROOT/lib:$LD_LIBRARY_PATH
```

**macOS:**
```bash
# Download ONNX Runtime for macOS
cd /opt
sudo wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-osx-x86_64-1.17.1.tgz
sudo tar -xzf onnxruntime-osx-x86_64-1.17.1.tgz
sudo mv onnxruntime-osx-x86_64-1.17.1 onnxruntime

export ONNX_ROOT=/opt/onnxruntime
export DYLD_LIBRARY_PATH=$ONNX_ROOT/lib:$DYLD_LIBRARY_PATH
```

**Windows:**
```powershell
# Download ONNX Runtime for Windows
Invoke-WebRequest -Uri "https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-win-x64-1.17.1.zip" -OutFile "onnxruntime.zip"
Expand-Archive onnxruntime.zip -DestinationPath C:\onnxruntime

$env:ONNX_ROOT = "C:\onnxruntime"
$env:PATH += ";C:\onnxruntime\lib"
```

### Option 2: Build from Source

```bash
git clone --recursive https://github.com/Microsoft/onnxruntime
cd onnxruntime
git checkout v1.17.1

# Build ONNX Runtime
./build.sh --config Release --build_shared_lib --parallel

# Install
cd build/Linux/Release
sudo make install
```

## SynapNIF Installation

### Step 1: Clone Repository

```bash
git clone https://github.com/leondavi/SynapNIF.git
cd SynapNIF
```

### Step 2: Configure Build

Create or modify `rebar.config`:

```erlang
{erl_opts, [debug_info]}.

{deps, []}.

{pre_hooks, [
    {"(linux|darwin|solaris)", compile, "make -C c_src"},
    {"(freebsd)", compile, "gmake -C c_src"}
]}.

{post_hooks, [
    {"(linux|darwin|solaris)", clean, "make -C c_src clean"},
    {"(freebsd)", clean, "gmake -C c_src clean"}
]}.

{port_specs, [
    {"priv/synap_torch_nif.so", [
        "c_src/synap_torch_nif.cpp"
    ]},
    {"priv/synap_onnx_nif.so", [
        "c_src/synap_onnx_nif.cpp"
    ]}
]}.

{port_env, [
    % PyTorch configuration
    {"CXXFLAGS", "$CXXFLAGS -std=c++14 -fPIC -I$TORCH_ROOT/include -I$TORCH_ROOT/include/torch/csrc/api/include"},
    {"LDFLAGS", "$LDFLAGS -L$TORCH_ROOT/lib -ltorch -ltorch_cpu -lc10"},
    
    % ONNX Runtime configuration  
    {"CXXFLAGS", "$CXXFLAGS -I$ONNX_ROOT/include"},
    {"LDFLAGS", "$LDFLAGS -L$ONNX_ROOT/lib -lonnxruntime"},
    
    % Conditional compilation flags
    {"CXXFLAGS", "$CXXFLAGS -DUSE_PYTORCH -DUSE_ONNX"}
]}.
```

### Step 3: Build SynapNIF

```bash
# Set environment variables
export TORCH_ROOT=/opt/libtorch
export ONNX_ROOT=/opt/onnxruntime
export LD_LIBRARY_PATH=$TORCH_ROOT/lib:$ONNX_ROOT/lib:$LD_LIBRARY_PATH

# Build the project
rebar3 compile

# Run tests
rebar3 eunit
rebar3 ct
```

### Step 4: Verify Installation

```bash
# Start Erlang shell
rebar3 shell

# Test PyTorch integration
1> synap_torch_nif:test_torch().
{ok,"PyTorch NIF is working with tensor support!"}

# Test ONNX integration  
2> synap_onnx_nif:test_onnx().
{ok,"ONNX NIF is working!"}

# Check versions
3> synapnif:get_backend_versions().
#{onnx => "1.17.1", pytorch => "2.2.2"}
```

## Configuration Options

### Environment Variables

```bash
# PyTorch configuration
export TORCH_ROOT=/path/to/libtorch
export TORCH_CUDA_ARCH_LIST="6.0;7.0;8.0"  # GPU architectures
export TORCH_CUDA_VERSION=11.8

# ONNX Runtime configuration
export ONNX_ROOT=/path/to/onnxruntime
export OMP_NUM_THREADS=4  # CPU parallelism

# SynapNIF configuration
export SYNAPNIF_DEBUG=1   # Enable debug output
export SYNAPNIF_GPU=1     # Enable GPU support
export SYNAPNIF_WORKERS=8 # Number of dirty scheduler threads
```

### Application Configuration

Create `config/sys.config`:

```erlang
[
    {synapnif, [
        {pytorch_enabled, true},
        {onnx_enabled, true},
        {gpu_enabled, true},
        {debug_level, info},
        {max_tensor_size, 1073741824},  % 1GB
        {async_timeout, 300000},        % 5 minutes
        {dirty_schedulers, 8}
    ]}
].
```

## Docker Installation

### Dockerfile

```dockerfile
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    wget \
    unzip \
    python3 \
    python3-pip \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Erlang/OTP
RUN wget https://packages.erlang-solutions.com/erlang-solutions_2.0_all.deb && \
    dpkg -i erlang-solutions_2.0_all.deb && \
    apt-get update && \
    apt-get install -y erlang && \
    rm erlang-solutions_2.0_all.deb

# Install rebar3
RUN wget https://s3.amazonaws.com/rebar3/rebar3 && \
    chmod +x rebar3 && \
    mv rebar3 /usr/local/bin/

# Install LibTorch
RUN cd /opt && \
    wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.2.2%2Bcpu.zip && \
    unzip libtorch-cxx11-abi-shared-with-deps-2.2.2+cpu.zip && \
    rm libtorch-cxx11-abi-shared-with-deps-2.2.2+cpu.zip

# Install ONNX Runtime
RUN cd /opt && \
    wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-linux-x64-1.17.1.tgz && \
    tar -xzf onnxruntime-linux-x64-1.17.1.tgz && \
    mv onnxruntime-linux-x64-1.17.1 onnxruntime && \
    rm onnxruntime-linux-x64-1.17.1.tgz

# Set environment variables
ENV TORCH_ROOT=/opt/libtorch
ENV ONNX_ROOT=/opt/onnxruntime
ENV LD_LIBRARY_PATH=$TORCH_ROOT/lib:$ONNX_ROOT/lib:$LD_LIBRARY_PATH

# Copy and build SynapNIF
COPY . /app
WORKDIR /app
RUN rebar3 compile

EXPOSE 4369
CMD ["rebar3", "shell"]
```

### Build and Run

```bash
# Build Docker image
docker build -t synapnif .

# Run container
docker run -it --rm synapnif

# For GPU support
docker run --gpus all -it --rm synapnif
```

## GPU Support (CUDA)

### NVIDIA CUDA Installation

```bash
# Ubuntu 20.04
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update
sudo apt-get install cuda-toolkit-11-8

# Add to PATH
export PATH=/usr/local/cuda-11.8/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.8/lib64:$LD_LIBRARY_PATH
```

### cuDNN Installation

```bash
# Download cuDNN from NVIDIA Developer website
# Extract and install
tar -xzf cudnn-linux-x86_64-8.9.7.29_cuda11-archive.tar.xz
sudo cp cudnn-*-archive/include/cudnn*.h /usr/local/cuda/include
sudo cp -P cudnn-*-archive/lib/libcudnn* /usr/local/cuda/lib64
sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64/libcudnn*
```

### Verify GPU Support

```bash
# Check NVIDIA driver
nvidia-smi

# Test PyTorch GPU support
rebar3 shell
1> synap_torch_nif:test_torch().
2> % Should report GPU availability if properly configured
```

## Troubleshooting

### Common Issues

#### 1. Library Not Found Errors

```bash
# Error: libtorch.so not found
export LD_LIBRARY_PATH=$TORCH_ROOT/lib:$LD_LIBRARY_PATH
sudo ldconfig

# Error: libonnxruntime.so not found  
export LD_LIBRARY_PATH=$ONNX_ROOT/lib:$LD_LIBRARY_PATH
sudo ldconfig
```

#### 2. Compilation Errors

```bash
# C++14 compiler required
export CXX=g++-7  # Or newer version
export CC=gcc-7

# Missing headers
sudo apt-get install libssl-dev zlib1g-dev
```

#### 3. Memory Issues

```bash
# Increase VM memory limits
export ERL_MAX_PORTS=65536
export ERL_MAX_ETS_TABLES=32768

# Adjust dirty scheduler threads
erl +SDio 8 +SDcpu 8
```

#### 4. Permission Issues

```bash
# Fix library permissions
sudo chmod -R 755 /opt/libtorch
sudo chmod -R 755 /opt/onnxruntime

# Add user to required groups
sudo usermod -a -G video $USER
```

### Debug Mode

Enable debug output for troubleshooting:

```bash
# Environment variable
export SYNAPNIF_DEBUG=1

# Application config
{synapnif, [{debug_level, debug}]}

# Runtime
application:set_env(synapnif, debug_level, debug).
```

### Performance Tuning

```bash
# Optimize for CPU
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# GPU memory management
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Erlang VM tuning
erl +sbwt very_long +sbwtdcpu very_long +sbwtdio very_long
```

### Getting Help

- **GitHub Issues**: https://github.com/leondavi/SynapNIF/issues
- **Documentation**: https://github.com/leondavi/SynapNIF/docs
- **Community**: Erlang/OTP forums and Discord

## Next Steps

After successful installation:

1. Read the [API Reference](api_reference.md)
2. Try the [Basic Examples](../examples/README.md)
3. Explore [Reinforcement Learning](reinforcement_learning.md)
4. Learn about [Transformer Models](transformers.md)
5. Understand [Async Operations](async_operations.md)
