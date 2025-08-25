#!/bin/bash
# Compilation script for SynapNIF with proper PyTorch support

# Force PyTorch compilation flags
export CXXFLAGS="-DUSE_PYTORCH"

# Clean and compile
rebar3 clean
rebar3 compile
