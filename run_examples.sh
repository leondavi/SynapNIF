#!/bin/bash

# Run SynapNIF examples with automatic model download for ONNX MNIST demos

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

MNIST_MODEL_URL="https://huggingface.co/onnxmodelzoo/mnist-8/resolve/main/mnist-8.onnx?download=1"
MNIST_MODEL_NAME="mnist-8.onnx"
MNIST_BASE_DIR="/tmp/synap_data/mnist"
MNIST_MODEL_DIR="$MNIST_BASE_DIR/model"
MNIST_MODEL_PATH="$MNIST_MODEL_DIR/$MNIST_MODEL_NAME"
MODELS_DIR="$PROJECT_ROOT/models"
EXAMPLE_MODEL_PATH="$MODELS_DIR/example.onnx"
TEST_MODEL_PATH="$PROJECT_ROOT/test_model.onnx"

log() {
    echo -e "[run_examples] $1"
}

download_mnist_model() {
    if [ -f "$MNIST_MODEL_PATH" ]; then
        log "✅ MNIST ONNX model already present at $MNIST_MODEL_PATH"
        return
    fi

    log "⬇️  Downloading MNIST ONNX model from Hugging Face..."
    mkdir -p "$MNIST_MODEL_DIR"

    if command -v curl >/dev/null 2>&1; then
        curl -L --fail --retry 3 "$MNIST_MODEL_URL" -o "$MNIST_MODEL_PATH"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "$MNIST_MODEL_PATH" "$MNIST_MODEL_URL"
    else
        echo "Error: curl or wget is required to download the MNIST model" >&2
        exit 1
    fi

    log "✅ Downloaded MNIST model to $MNIST_MODEL_PATH"
}

prepare_example_models() {
    download_mnist_model

    mkdir -p "$MODELS_DIR"

    if [ ! -f "$EXAMPLE_MODEL_PATH" ]; then
        cp "$MNIST_MODEL_PATH" "$EXAMPLE_MODEL_PATH"
        log "📁 Copied model to $EXAMPLE_MODEL_PATH"
    else
        log "✅ Found $EXAMPLE_MODEL_PATH"
    fi

    if [ ! -f "$TEST_MODEL_PATH" ]; then
        cp "$MNIST_MODEL_PATH" "$TEST_MODEL_PATH"
        log "📁 Copied model to $TEST_MODEL_PATH"
    else
        log "✅ Found $TEST_MODEL_PATH"
    fi
}

ensure_build() {
    local torch_so="$PROJECT_ROOT/priv/synap_torch_nif.so"
    local onnx_so="$PROJECT_ROOT/priv/synap_onnx_nif.so"

    if [ -f "$torch_so" ] && [ -f "$onnx_so" ]; then
        log "✅ NIF libraries already built"
        return
    fi

    log "⚙️  Building SynapNIF before running examples..."
    "$PROJECT_ROOT/SynapNifBuild.sh" compile
}

log "Running SynapNIF Examples..."

prepare_example_models
ensure_build

# Start Erlang shell and run examples
erl -pa "$PROJECT_ROOT/_build/default/lib/synapnif/ebin" \
    -pa "$PROJECT_ROOT/examples" \
    -noshell -eval "
        application:start(synapnif),
        io:format('~n=== Running Examples ===~n'),
        tensor_operations:run(),
        simple_torch:run(),
        simple_onnx:run(),
        io:format('~n=== All Examples Completed ===~n'),
        application:stop(synapnif),
        halt(0).
    "

log "Examples completed successfully!"
