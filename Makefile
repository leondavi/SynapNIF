PROJECT = synapnif
PROJECT_DESCRIPTION = Erlang NIF for PyTorch and ONNX
PROJECT_VERSION = 1.0.0

# Erlang applications
DEPS = 
BUILD_DEPS = 
DEP_PLUGINS = 

# C++ compilation
CXXFLAGS = -std=c++17 -Wall -Wextra -O2 -fPIC
LDFLAGS = -shared

# Platform detection
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    CXXFLAGS += -undefined dynamic_lookup
    SO_EXT = .so
else
    SO_EXT = .so
endif

# Erlang paths
ERL_ROOT = $(shell erl -eval 'io:format("~s~n", [code:root_dir()]), halt().' -noshell)
EI_INCLUDE = $(ERL_ROOT)/usr/include
EI_LIB = $(ERL_ROOT)/usr/lib

# Include paths
INCLUDES = -I./include -I$(EI_INCLUDE) -I$(EI_INCLUDE)/ei

# Libraries
LIBS = -L$(EI_LIB) -lei -lerl_interface

# PyTorch configuration
ifdef TORCH_ROOT
    TORCH_INCLUDES = -I$(TORCH_ROOT)/include -I$(TORCH_ROOT)/include/torch/csrc/api/include
    TORCH_LIBS = -L$(TORCH_ROOT)/lib -ltorch -ltorch_cpu -lc10
    CXXFLAGS += -DHAVE_TORCH $(TORCH_INCLUDES)
    LIBS += $(TORCH_LIBS)
endif

# ONNX configuration
ifdef ONNX_ROOT
    ONNX_INCLUDES = -I$(ONNX_ROOT)/include
    ONNX_LIBS = -L$(ONNX_ROOT)/lib -lonnxruntime
    CXXFLAGS += -DHAVE_ONNX $(ONNX_INCLUDES)
    LIBS += $(ONNX_LIBS)
endif

# Source files
SOURCES = c_src/synapnif_common.cpp c_src/torch_nif.cpp c_src/onnx_nif.cpp
OBJECTS = $(SOURCES:.cpp=.o)
TARGET = priv/$(PROJECT)$(SO_EXT)

.PHONY: all clean setup-torch setup-onnx deps compile examples test

all: deps compile

deps:
	@echo "Checking dependencies..."
	@if [ ! -d "build/libtorch" ] && [ ! -d "build/onnxruntime" ]; then \
		echo "Error: Neither PyTorch nor ONNX Runtime found."; \
		echo "Please run 'make setup-torch' and/or 'make setup-onnx' first."; \
		exit 1; \
	fi

compile: $(TARGET)

$(TARGET): $(OBJECTS)
	@mkdir -p priv
	$(CXX) $(LDFLAGS) -o $@ $^ $(LIBS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

setup-torch:
	@echo "Setting up PyTorch..."
	./setup_torch.sh
	@echo "Now run: export TORCH_ROOT=$$(pwd)/build/libtorch"

setup-onnx:
	@echo "Setting up ONNX Runtime..."
	./setup_onnx.sh
	@echo "Now run: export ONNX_ROOT=$$(pwd)/build/onnxruntime"

examples: compile
	@echo "Compiling examples..."
	erlc -o examples examples/*.erl -I src

test: compile
	@echo "Running tests..."
	erl -pa ebin -pa examples -noshell -eval "torch_example:simple_tensor_example(), onnx_example:simple_tensor_example(), common_example:compare_backends(), halt()."

clean:
	rm -f $(OBJECTS)
	rm -f $(TARGET)
	rm -f examples/*.beam
	rm -rf ebin

distclean: clean
	rm -rf build

help:
	@echo "Available targets:"
	@echo "  all         - Build everything (default)"
	@echo "  deps        - Check dependencies"
	@echo "  compile     - Compile the NIF library"
	@echo "  setup-torch - Download and setup PyTorch"
	@echo "  setup-onnx  - Download and setup ONNX Runtime"
	@echo "  examples    - Compile example files"
	@echo "  test        - Run basic tests"
	@echo "  clean       - Clean build artifacts"
	@echo "  distclean   - Clean everything including downloads"
	@echo "  help        - Show this help message"

include erlang.mk
