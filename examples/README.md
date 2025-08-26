# SynapNIF Examples

This directory contains comprehensive examples demonstrating the capabilities of SynapNIF across different domains:

## Quick Start

### Interactive Mode
Run the examples script without arguments to get an interactive menu:

```bash
./examples.sh
```

### Direct Execution
Run a specific example directly by number or name:

```bash
# By number (menu option numbers)
./examples.sh 11                    # Run DQN CartPole (option 11)
./examples.sh 16                    # Run BERT sentiment analysis (option 16)
./examples.sh 22                    # Run all basic examples (option 22)

# By name (example names)
./examples.sh dqn_cartpole          # Run DQN CartPole example
./examples.sh bert_sentiment        # Run BERT sentiment analysis
./examples.sh simple_torch          # Run simple PyTorch example
```

### Batch Execution
Run groups of examples:

```bash
./examples.sh all_basic             # Run all basic examples
./examples.sh all_rl                # Run all RL examples
./examples.sh all_transformer       # Run all transformer examples
```

### Utility Commands
```bash
./examples.sh list                  # List all available examples
./examples.sh help                  # Show help message
./examples.sh build                 # Build project only
```

## 🎯 **Enhanced Input Options**

The script now accepts multiple input formats for maximum flexibility:

### Command Line Usage
```bash
# By menu number (1-25)
./examples.sh 11                    # DQN CartPole
./examples.sh 16                    # BERT sentiment analysis

# By example name  
./examples.sh dqn_cartpole          # DQN CartPole
./examples.sh bert_sentiment        # BERT sentiment analysis

# Special commands
./examples.sh all_rl                # Run all RL examples
./examples.sh build                 # Build project only
```

### Interactive Menu
When running without arguments, the menu accepts both:
- **Numbers**: Enter `11` to run DQN CartPole
- **Names**: Enter `dqn_cartpole` to run DQN CartPole directly

```
Please select an option (0-25) or enter example name: 11
Please select an option (0-25) or enter example name: dqn_cartpole
```

Both inputs above will run the same example!

## Example Categories

### 🔧 Basic Examples
- **simple_torch** - Simple PyTorch tensor operations
- **simple_onnx** - Simple ONNX tensor operations  
- **tensor_operations** - Advanced tensor operations comparison
- **tensor_compare** - Compare PyTorch and ONNX tensor operations

### 🧠 Backend Examples
- **torch_tensor** - PyTorch tensor creation and manipulation
- **torch_operations** - PyTorch tensor mathematical operations
- **onnx_tensor** - ONNX tensor creation and manipulation
- **onnx_operations** - ONNX tensor mathematical operations
- **backend_compare** - Compare PyTorch and ONNX backends
- **benchmark** - Benchmark tensor operations across backends

### 🤖 Reinforcement Learning Examples
- **dqn_cartpole** - Deep Q-Network training on CartPole environment
- **ppo_lunar** - PPO training on Lunar Lander environment
- **a3c_atari** - A3C training on Atari games
- **multi_agent** - Multi-agent cooperation training
- **curriculum** - Curriculum learning example

### 🧠 Transformer Examples
- **bert_sentiment** - BERT fine-tuning for sentiment analysis
- **gpt_generation** - GPT text generation example
- **transformer_translation** - Transformer model for translation
- **vision_transformer** - Vision Transformer for image classification
- **bert_qa** - BERT fine-tuning for question answering
- **custom_transformer** - Custom transformer architecture example

## Example Files

### Core Example Modules
- `rl_examples.erl` - Reinforcement learning algorithms (DQN, PPO, A3C)
- `transformer_examples.erl` - Transformer architectures (BERT, GPT, ViT)
- `torch_example.erl` - PyTorch-specific examples
- `onnx_example.erl` - ONNX-specific examples
- `common_example.erl` - Cross-backend comparison examples
- `simple_torch.erl` - Basic PyTorch usage
- `simple_onnx.erl` - Basic ONNX usage
- `tensor_operations.erl` - Advanced tensor operations

## Prerequisites

Before running examples, ensure you have:

1. **Erlang/OTP 24.0+** installed
2. **Rebar3** build tool
3. **PyTorch LibTorch 2.2.2+** (for PyTorch examples)
4. **ONNX Runtime 1.17.1+** (for ONNX examples)

See the [Installation Guide](../docs/installation.md) for detailed setup instructions.

## Running Examples

### First Time Setup
```bash
# Clone the repository
git clone https://github.com/leondavi/SynapNIF.git
cd SynapNIF

# Make examples script executable
chmod +x examples.sh

# Run interactive menu
./examples.sh
```

### Example Output
When you run an example, you'll see output like:

```
[2025-08-26 10:30:45] Building SynapNIF project...
[INFO] Project built successfully
[2025-08-26 10:30:47] Running: Deep Q-Network training on CartPole environment
[INFO] Module: rl_examples, Function: dqn_cartpole

=== SynapNIF Example: Deep Q-Network training on CartPole environment ===
Module: rl_examples
Function: dqn_cartpole
Time: 2025-08-26T10:30:47Z

Starting DQN CartPole training
Episode 100: Reward = 195.5, Epsilon = 0.950
Episode 200: Reward = 198.2, Epsilon = 0.903
...
DQN training completed

=== Example completed successfully ===
Result: ok
[2025-08-26 10:32:15] Example 'Deep Q-Network training on CartPole environment' completed successfully
```

## Troubleshooting

### Common Issues

1. **Build Failures**
   ```bash
   # Clean and rebuild
   rebar3 clean
   ./examples.sh build
   ```

2. **Missing Dependencies**
   ```bash
   # Check Erlang installation
   erl -eval 'halt().'
   
   # Check rebar3 installation
   rebar3 version
   ```

3. **Library Path Issues**
   ```bash
   # Set environment variables
   export TORCH_ROOT=/path/to/libtorch
   export ONNX_ROOT=/path/to/onnxruntime
   export LD_LIBRARY_PATH=$TORCH_ROOT/lib:$ONNX_ROOT/lib:$LD_LIBRARY_PATH
   ```

### Debug Mode
For detailed debugging, you can run examples manually:

```bash
cd SynapNIF
rebar3 shell
> rl_examples:dqn_cartpole().
```

## Contributing

To add new examples:

1. Create a new `.erl` file in the `examples/` directory
2. Export your example functions
3. Add entries to the `examples.sh` script in the `EXAMPLES` and `DESCRIPTIONS` arrays
4. Update this README with the new example information

## Documentation

For detailed documentation about the APIs used in these examples:

- [API Reference](../docs/api_reference.md)
- [Reinforcement Learning Guide](../docs/reinforcement_learning.md)
- [Transformer Guide](../docs/transformers.md)
- [Async Operations Guide](../docs/async_operations.md)
- [PyTorch NIF Guide](../docs/pytorch_nif.md)

## Support

- **GitHub Issues**: https://github.com/leondavi/SynapNIF/issues
- **Documentation**: https://github.com/leondavi/SynapNIF/docs
- **Examples Directory**: You are here! 🎯
