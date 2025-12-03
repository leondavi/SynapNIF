# SynapNIF

Erlang NIF (Native Implemented Functions) for PyTorch and ONNX ## Architecture

### Core Components

1. **synapnif.erl**: Main NIF module with low-level functions
2. **ml_predict_statem.erl and ml_train_statem.erl**: Specialized state machines for ML operations
3. **torch_tensor.erl**: PyTorch tensor utilities
4. **onnx_tensor.erl**: ONNX tensor utilities

### State Machines

#### ml_predict_statem (Prediction/Inference)
- **Backends**: Both PyTorch and ONNX supported
- **States**: idle → loading → ready → predicting
- **Checkpoint Support**: 
  - PyTorch: File and message-based checkpoint loading
  - ONNX: Regular model loading only

#### ml_train_statem (Training)
- **Backends**: PyTorch only (ONNX training not supported)
- **States**: idle → loading → ready → training → saving_checkpoint
- **Features**: Training parameters, checkpoint save/load, model training

### Training vs Prediction

```erlang
%% For prediction/inference (both PyTorch and ONNX)
{ok, PredictSM} = ml_predict_statem:start_link(torch), % or onnx
ok = ml_predict_statem:load_model(PredictSM, "model.pt"),
{ok, Outputs} = ml_predict_statem:predict(PredictSM, [Inputs]).

%% For training (PyTorch only)
{ok, TrainSM} = ml_train_statem:start_link(torch),
ok = ml_train_statem:set_training_params(TrainSM, #{learning_rate => 0.001}),
ok = ml_train_statem:load_model(TrainSM, "model.pt"),
ok = ml_train_statem:train(TrainSM, TrainData, Labels, Epochs),
ok = ml_train_statem:save_checkpoint(TrainSM, "checkpoint.pth").

%% Checkpoint loading from file or message
ok = ml_predict_statem:load_checkpoint(PredictSM, "checkpoint.pth"),
ok = ml_predict_statem:load_checkpoint_from_message(PredictSM, CheckpointBinary).
```

SynapNIF provides specialized state machines for machine learning operations in Erlang applications, supporting both PyTorch and ONNX models with separate training and prediction workflows.

## Features

- **Dual Backend Support**: Both PyTorch and ONNX Runtime backends
- **Specialized State Machines**: 
  - `ml_predict_statem`: For inference operations (both PyTorch and ONNX)
  - `ml_train_statem`: For training operations (PyTorch only)
- **Checkpoint Support**: Save/load model checkpoints from files or binary messages
- **Tensor Operations**: Native tensor creation and manipulation for both backends
- **Type Safety**: Erlang specs and type checking
- **Resource Management**: Automatic memory management for models and tensors
- **Cross-platform**: Supports macOS, Linux (x86_64 and ARM64)

## Prerequisites

- Erlang/OTP 24+ 
- Rebar3
- C++17 compatible compiler (GCC 7+ or Clang 5+)
- CMake 3.16+ (for manual builds)

## Quick Start

> **Note**: SynapNIF now supports both Linux and macOS! The build process has been unified with `SynapNifBuild.sh`.

### 1. Setup Dependencies and Build

Use the unified build script for both Linux and macOS:

```bash
# Setup all dependencies (PyTorch and ONNX Runtime)
./SynapNifBuild.sh setup

# Compile the project
./SynapNifBuild.sh compile

# Or setup only specific backend
./SynapNifBuild.sh setup --skip-onnx    # PyTorch only
./SynapNifBuild.sh setup --skip-torch   # ONNX only
```

### Alternative: Manual Setup

You can also run the setup scripts individually:

```bash
# PyTorch support
./scripts/setup_torch.sh
# ONNX Runtime support  
./scripts/setup_onnx.sh

# Then compile
./SynapNifBuild.sh compile
```

### 2. Start Erlang Shell

```bash
# Using the build script (automatically sets library paths)
./SynapNifBuild.sh shell

# Or manually with rebar3
rebar3 shell
```

### 3. Basic Usage

```erlang
% Create a PyTorch model manager
{ok, TorchStatem} = ml_predict_statem:start_link(torch).

% Load a model
ok = ml_predict_statem:load_model(TorchStatem, "path/to/model.pt").

% Create input tensors
{ok, InputTensor} = torch_tensor:from_list([1.0, 2.0, 3.0, 4.0], [2, 2]).

% Run prediction
{ok, Outputs} = ml_predict_statem:predict(TorchStatem, [InputTensor]).

% Create an ONNX model manager
{ok, ONNXStatem} = ml_predict_statem:start_link(onnx).
ok = ml_predict_statem:load_model(ONNXStatem, "path/to/model.onnx").

% Create ONNX tensors
{ok, ONNXTensor} = onnx_tensor:from_list([1.0, 2.0, 3.0, 4.0], [2, 2]).
{ok, ONNXOutputs} = ml_predict_statem:predict(ONNXStatem, [ONNXTensor]).
```

## Architecture

### Core Components

1. **synapnif.erl**: Main NIF module with low-level functions
2. **ml_statem.erl**: State machine for model lifecycle management
3. **torch_tensor.erl**: PyTorch tensor utilities
4. **onnx_tensor.erl**: ONNX tensor utilities

### State Machine States

- **idle**: Model created but not loaded
- **loading**: Model is being loaded (future async support)
- **ready**: Model loaded and ready for inference
- **predicting**: Running inference (future async support)

## API Reference

### Model Management

```erlang
% Create model state machine
{ok, StateMachine} = ml_predict_statem:start_link(Backend).
{ok, StateMachine} = ml_predict_statem:start_link(Name, Backend).

% Load model from file
ok = ml_predict_statem:load_model(StateMachine, ModelPath).

% Run prediction
{ok, Outputs} = ml_predict_statem:predict(StateMachine, Inputs).

% Get model information
Info = ml_predict_statem:get_model_info(StateMachine).
```

### PyTorch Tensors

```erlang
% Create tensors
{ok, Tensor} = torch_tensor:new([3, 3]).
{ok, Tensor} = torch_tensor:from_list(Data, Shape).
{ok, Tensor} = torch_tensor:zeros([2, 2]).
{ok, Tensor} = torch_tensor:ones([2, 2]).
{ok, Tensor} = torch_tensor:rand([2, 2]).

% Tensor operations
{ok, Data} = torch_tensor:to_list(Tensor).
{ok, Shape} = torch_tensor:shape(Tensor).
{ok, DataType} = torch_tensor:dtype(Tensor).
{ok, Size} = torch_tensor:size(Tensor).
```

### ONNX Tensors

```erlang
% Create tensors
{ok, Tensor} = onnx_tensor:new([3, 3]).
{ok, Tensor} = onnx_tensor:from_list(Data, Shape).
{ok, Tensor} = onnx_tensor:zeros([2, 2]).
{ok, Tensor} = onnx_tensor:ones([2, 2]).
{ok, Tensor} = onnx_tensor:rand([2, 2]).

% Tensor operations  
{ok, Data} = onnx_tensor:to_list(Tensor).
{ok, Shape} = onnx_tensor:shape(Tensor).
{ok, DataType} = onnx_tensor:dtype(Tensor).
{ok, Size} = onnx_tensor:size(Tensor).
```

## Examples

See the `examples/` directory for complete usage examples:

- `simple_torch.erl`: Basic PyTorch model usage
- `simple_onnx.erl`: Basic ONNX model usage  
- `image_classification.erl`: Image classification example
- `tensor_operations.erl`: Tensor manipulation examples

## Building from Source

### Manual Build with CMake

If you prefer to use CMake directly:

```bash
# Setup dependencies
./scripts/setup_torch.sh  # and/or ./scripts/setup_onnx.sh

# Set environment variables
export TORCH_ROOT="$(pwd)/build/libtorch"  # if using PyTorch
export ONNX_ROOT="$(pwd)/build/onnxruntime"  # if using ONNX

# Build with CMake
mkdir -p build/cmake
cd build/cmake
cmake -DCMAKE_BUILD_TYPE=Release ../..
make -j$(nproc)
```

### Environment Variables

- `TORCH_ROOT`: Path to LibTorch installation
- `ONNX_ROOT`: Path to ONNX Runtime installation
- `ERL_EI_INCLUDE_DIR`: Path to Erlang EI headers (auto-detected)

## Testing

Run the test suite:

```bash
rebar3 eunit
rebar3 ct
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Troubleshooting

### Common Issues

1. **Build fails with "PyTorch not found"**
   - Run `./scripts/setup_torch.sh` and ensure `TORCH_ROOT` is set
   
2. **Build fails with "ONNX Runtime not found"**  
   - Run `./scripts/setup_onnx.sh` and ensure `ONNX_ROOT` is set

3. **Runtime errors loading NIF**
   - Check that the shared library dependencies are in your library path
   - On macOS: `export DYLD_LIBRARY_PATH=$TORCH_ROOT/lib:$ONNX_ROOT/lib:$DYLD_LIBRARY_PATH`
   - On Linux: `export LD_LIBRARY_PATH=$TORCH_ROOT/lib:$ONNX_ROOT/lib:$LD_LIBRARY_PATH`

4. **Segmentation faults**
   - Ensure tensor backends match the model backend
   - Check that tensors have the correct shape for your model

### Debug Build

For debugging, build with debug symbols:

```bash
rebar3 as debug compile
```

## Performance Notes

- Tensors are passed by reference to avoid copying large data
- The state machine prevents concurrent operations that could cause race conditions
- Memory is automatically managed through Erlang's garbage collector and NIF resource management

## Roadmap

- [ ] Async prediction support
- [ ] GPU support for both backends
- [ ] More tensor operations (reshape, arithmetic, etc.)
- [ ] Model quantization support
- [ ] Batch processing utilities
- [ ] WebAssembly backend support
