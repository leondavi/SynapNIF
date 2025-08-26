# SynapNIF: Advanced Neural Network Interface for Erlang

SynapNIF is a comprehensive Erlang library that provides high-performance bindings for PyTorch and ONNX Runtime, enabling advanced machine learning capabilities including reinforcement learning and transformer architectures.

## Features

- **PyTorch Integration**: Full support for training, inference, and model management
- **ONNX Runtime**: Optimized inference for ONNX models
- **Reinforcement Learning**: Built-in support for RL algorithms (DQN, PPO, A3C)
- **Transformer Support**: Attention mechanisms, BERT, GPT-style models
- **Async Operations**: Non-blocking dirty NIF operations with message passing
- **State Machine Architecture**: Robust state management for ML workflows
- **Memory Safety**: Proper resource management and cleanup

## Quick Start

```erlang
% Start the application
application:start(synapnif).

% Train a simple neural network
{ok, TrainPid} = ml_train_statem:start_link(torch),
{ok, ModelRef} = ml_train_statem:load_model(TrainPid, <<"path/to/model.pt">>),
{ok, Loss} = ml_train_statem:train(TrainPid, InputData, TargetData, #{learning_rate => 0.001}).

% Run inference
{ok, PredictPid} = ml_predict_statem:start_link(torch),
{ok, ModelRef} = ml_predict_statem:load_model(PredictPid, <<"path/to/model.pt">>),
{ok, Output} = ml_predict_statem:predict(PredictPid, InputTensor).
```

## Architecture

SynapNIF uses a layered architecture:

1. **NIF Layer**: C++ bindings to PyTorch and ONNX
2. **Async Layer**: Erlang wrappers with message passing
3. **State Machine Layer**: High-level workflow management
4. **Application Layer**: User-friendly APIs

## Documentation

- [PyTorch NIF Documentation](pytorch_nif.md)
- [ONNX NIF Documentation](onnx_nif.md)
- [Reinforcement Learning Guide](reinforcement_learning.md)
- [Transformer Models Guide](transformers.md)
- [Async Operations Guide](async_operations.md)
- [API Reference](api_reference.md)
- [Examples](../examples/README.md)

## Installation

See [Installation Guide](installation.md) for detailed setup instructions.
