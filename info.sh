#!/bin/bash

# Project summary and quick commands

echo "SynapNIF - Erlang NIF for PyTorch and ONNX"
echo "==========================================="
echo ""

echo "Quick Start Commands:"
echo "1. Setup dependencies:"
echo "   ./setup_torch.sh      # For PyTorch support"
echo "   ./setup_onnx.sh       # For ONNX support"
echo ""

echo "2. Build project:"
echo "   ./build.sh"
echo ""

echo "3. Run examples:"
echo "   ./run_examples.sh"
echo ""

echo "4. Start development shell:"
echo "   rebar3 shell"
echo ""

echo "5. Run tests:"
echo "   rebar3 eunit"
echo "   rebar3 ct"
echo ""

echo "Project Structure:"
echo "├── src/                 # Erlang source files"
echo "│   ├── synapnif.erl    # Main NIF module"
echo "│   ├── ml_statem.erl   # State machine for model management"
echo "│   ├── torch_tensor.erl # PyTorch tensor utilities"
echo "│   └── onnx_tensor.erl  # ONNX tensor utilities"
echo "├── c_src/              # C++ NIF implementation"
echo "├── include/            # C++ header files"
echo "├── examples/           # Usage examples"
echo "├── test/               # Test suites"
echo "└── config/             # Configuration files"
echo ""

echo "Key Features:"
echo "• Dual backend support (PyTorch & ONNX)"
echo "• Common state machine interface"
echo "• Native tensor operations"
echo "• Automatic resource management"
echo "• Cross-platform support"

if [ ! -d "build/libtorch" ] && [ ! -d "build/onnxruntime" ]; then
    echo ""
    echo "⚠️  No ML backends found. Run setup_torch.sh and/or setup_onnx.sh first."
fi

if [ ! -f "priv/synapnif.so" ]; then
    echo ""
    echo "⚠️  Project not built yet. Run ./build.sh to compile."
fi
