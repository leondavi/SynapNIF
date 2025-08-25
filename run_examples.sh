#!/bin/bash

# Run examples script

set -e

echo "Running SynapNIF Examples..."

# Check if the project is built
if [ ! -f "priv/synapnif.so" ]; then
    echo "NIF library not found. Building project first..."
    ./build.sh
fi

# Start Erlang shell and run examples
erl -pa _build/default/lib/synapnif/ebin -pa examples -noshell -eval "
    application:start(synapnif),
    
    io:format('~n=== Running Examples ===~n'),
    
    % Run tensor operations example
    tensor_operations:run(),
    
    % Run PyTorch example
    simple_torch:run(),
    
    % Run ONNX example  
    simple_onnx:run(),
    
    io:format('~n=== All Examples Completed ===~n'),
    
    application:stop(synapnif),
    halt(0).
"

echo "Examples completed successfully!"
