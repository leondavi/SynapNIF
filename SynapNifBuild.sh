#!/bin/bash

# SynapNIF Build Script
# Comprehensive build script for Linux and macOS
# This script handles dependency setup, compilation, cleaning, and testing

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

usage() {
    cat << EOF
Usage: $0 [COMMAND] [OPTIONS]

Commands:
  setup           - Setup dependencies (PyTorch and ONNX Runtime)
  compile         - Compile the project (default)
  clean           - Clean build artifacts
  clean-all       - Clean everything including dependencies
  test            - Run tests
  shell           - Start rebar3 shell with library paths set
  help            - Show this help message

Options:
    --skip-torch       - Skip PyTorch setup/check
    --skip-onnx        - Skip ONNX Runtime setup/check
    --no-auto-setup    - Do not auto-run setup when dependencies are missing
    --debug            - Enable debug output

Examples:
  $0 setup                    # Setup all dependencies
  $0 setup --skip-onnx        # Setup only PyTorch
  $0 compile                  # Compile the project
  $0 clean && $0 compile      # Clean build
  $0 test                     # Run tests
  $0 shell                    # Start Erlang shell

Environment Variables:
  TORCH_ROOT      - Override PyTorch installation path
  ONNX_ROOT       - Override ONNX Runtime installation path

EOF
}

log() {
    echo -e "${BLUE}[BUILD]${NC} $1"
}

success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

debug() {
    if [ "$DEBUG_MODE" = "true" ]; then
        echo -e "${BLUE}[DEBUG]${NC} $1"
    fi
}

# Detect OS
detect_os() {
    OS=$(uname -s)
    ARCH=$(uname -m)
    
    case "$OS" in
        Linux*)     OS_TYPE="Linux";;
        Darwin*)    OS_TYPE="macOS";;
        *)          OS_TYPE="UNKNOWN";;
    esac
    
    log "Detected OS: $OS_TYPE ($ARCH)"
}

# Check if dependencies are installed
check_dependencies() {
    log "Checking build dependencies..."
    
    local missing_deps=()
    
    # Check for required tools
    for cmd in rebar3 c++ cmake curl tar unzip; do
        if ! command -v $cmd &> /dev/null; then
            missing_deps+=("$cmd")
        fi
    done
    
    # Check for Erlang
    if ! command -v erl &> /dev/null; then
        missing_deps+=("erlang")
    fi
    
    if [ ${#missing_deps[@]} -ne 0 ]; then
        error "Missing dependencies: ${missing_deps[*]}"
        echo ""
        echo "Installation instructions:"
        if [ "$OS_TYPE" = "Linux" ]; then
            echo "  Ubuntu/Debian: sudo apt-get install erlang rebar3 g++ cmake curl"
            echo "  Fedora/RHEL:   sudo dnf install erlang rebar3 gcc-c++ cmake curl"
        elif [ "$OS_TYPE" = "macOS" ]; then
            echo "  macOS: brew install erlang rebar3 cmake"
        fi
        exit 1
    fi
    
    success "All required tools are installed"
}

# Setup dependencies
setup_dependencies() {
    log "Setting up dependencies..."
    cd "$PROJECT_ROOT"
    
    if [ "$SKIP_TORCH" != "true" ]; then
        log "Setting up PyTorch..."
        if [ -f "./scripts/setup_torch.sh" ]; then
            ./scripts/setup_torch.sh
        else
            error "setup_torch.sh not found in scripts/"
            exit 1
        fi
    else
        warning "Skipping PyTorch setup (--skip-torch specified)"
    fi
    
    if [ "$SKIP_ONNX" != "true" ]; then
        log "Setting up ONNX Runtime..."
        if [ -f "./scripts/setup_onnx.sh" ]; then
            ./scripts/setup_onnx.sh
        else
            error "setup_onnx.sh not found in scripts/"
            exit 1
        fi
    else
        warning "Skipping ONNX Runtime setup (--skip-onnx specified)"
    fi
    
    success "Dependencies setup complete"
    
    # Show next steps
    echo ""
    log "Next steps:"
    echo "  1. Run: $0 compile"
    echo "  2. Test: $0 test"
    echo "  3. Shell: $0 shell"
}

# Set environment variables for compilation
set_environment() {
    # Use custom paths if provided, otherwise use defaults
    if [ -z "$TORCH_ROOT" ]; then
        export TORCH_ROOT="$PROJECT_ROOT/_build/deps/libtorch"
    fi
    
    if [ -z "$ONNX_ROOT" ]; then
        export ONNX_ROOT="$PROJECT_ROOT/build/onnxruntime"
    fi
    
    # Add library paths
    if [ "$OS_TYPE" = "Linux" ]; then
        export LD_LIBRARY_PATH="$TORCH_ROOT/lib:$ONNX_ROOT/lib:${LD_LIBRARY_PATH:-}"
        debug "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
    elif [ "$OS_TYPE" = "macOS" ]; then
        export DYLD_LIBRARY_PATH="$TORCH_ROOT/lib:$ONNX_ROOT/lib:${DYLD_LIBRARY_PATH:-}"
        debug "DYLD_LIBRARY_PATH=$DYLD_LIBRARY_PATH"
    fi
    
    # Force PyTorch and ONNX compilation flags
    export CXXFLAGS="${CXXFLAGS:-} -DUSE_PYTORCH -DUSE_ONNX"
    
    debug "TORCH_ROOT=$TORCH_ROOT"
    debug "ONNX_ROOT=$ONNX_ROOT"
    debug "CXXFLAGS=$CXXFLAGS"
}

# Verify dependencies
verify_dependencies() {
    log "Verifying dependencies..."
    
    local missing=false
    
    if [ "$SKIP_TORCH" != "true" ]; then
        if [ ! -d "$TORCH_ROOT" ]; then
            warning "PyTorch (LibTorch) not found at: $TORCH_ROOT"
            missing=true
        else
            debug "Found PyTorch at: $TORCH_ROOT"
        fi
    fi
    
    if [ "$SKIP_ONNX" != "true" ]; then
        if [ ! -d "$ONNX_ROOT" ]; then
            warning "ONNX Runtime not found at: $ONNX_ROOT"
            missing=true
        else
            debug "Found ONNX Runtime at: $ONNX_ROOT"
        fi
    fi
    
    if [ "$missing" = "true" ]; then
        error "Dependencies not found. Run '$0 setup' first."
        return 1
    fi
    
    success "Dependencies verified"
    return 0
}

# Ensure dependencies exist, optionally auto-running setup
ensure_dependencies() {
    set_environment

    if verify_dependencies; then
        return 0
    fi

    if [ "$AUTO_SETUP" != "true" ]; then
        return 1
    fi

    log "Attempting to run setup because dependencies are missing..."

    if [ -t 0 ]; then
        read -p "Run './$0 setup' now? (Y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Nn]$ ]]; then
            warning "Auto-setup skipped by user"
            return 1
        fi
    fi

    check_dependencies
    setup_dependencies
    set_environment
    verify_dependencies
}

# Compile the project
compile() {
    log "Compiling SynapNIF..."
    cd "$PROJECT_ROOT"
    
    # Ensure dependencies are available
    if ! ensure_dependencies; then
        error "Cannot compile without dependencies. Run '$0 setup' first."
        exit 1
    fi
    
    log "Environment configured:"
    log "  OS: $OS_TYPE ($ARCH)"
    log "  TORCH_ROOT: $TORCH_ROOT"
    log "  ONNX_ROOT: $ONNX_ROOT"
    
    # Clean previous build
    log "Cleaning previous build..."
    rebar3 clean
    
    # Compile with rebar3
    log "Running rebar3 compile..."
    if rebar3 compile; then
        success "Compilation completed successfully"
    else
        error "Compilation failed"
        exit 1
    fi
    
    # Show built artifacts
    echo ""
    log "Built artifacts:"
    if ls priv/*.so 1> /dev/null 2>&1; then
        ls -lh priv/*.so
    else
        warning "No .so files found in priv/ directory"
    fi
}

# Clean build artifacts
clean() {
    log "Cleaning build artifacts..."
    cd "$PROJECT_ROOT"
    
    rebar3 clean
    
    # Clean object files
    if [ -f "$PROJECT_ROOT/scripts/clean_objects.sh" ]; then
        "$PROJECT_ROOT/scripts/clean_objects.sh" 2>/dev/null || true
    fi
    
    # Remove built artifacts
    rm -f priv/*.so
    rm -f c_src/*.o c_src/*.d
    
    success "Clean completed"
}

# Clean everything including dependencies
clean_all() {
    log "Cleaning everything (including dependencies)..."
    cd "$PROJECT_ROOT"
    
    # Confirm before deleting dependencies
    read -p "This will delete all build artifacts and downloaded dependencies. Continue? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        log "Clean cancelled"
        return
    fi
    
    rebar3 clean
    rm -rf _build
    rm -rf build
    rm -f c_src/*.o c_src/*.d
    rm -f priv/*.so
    
    success "Full clean completed"
    log "Run '$0 setup' to download dependencies again"
}

# Run tests
run_tests() {
    log "Running tests..."
    cd "$PROJECT_ROOT"
    
    if ! ensure_dependencies; then
        error "Cannot run tests without dependencies. Run '$0 setup' first."
        exit 1
    fi
    
    log "Running eunit tests..."
    if rebar3 eunit; then
        success "Tests passed"
    else
        error "Tests failed"
        exit 1
    fi
}

# Start Erlang shell
start_shell() {
    log "Starting Erlang shell..."
    cd "$PROJECT_ROOT"
    
    if ! ensure_dependencies; then
        error "Cannot start shell without dependencies. Run '$0 setup' first."
        exit 1
    fi
    
    log "Library paths configured for $OS_TYPE"
    log "Starting rebar3 shell..."
    echo ""
    
    rebar3 shell
}

# Parse command line arguments
SKIP_TORCH="false"
SKIP_ONNX="false"
DEBUG_MODE="false"
AUTO_SETUP="true"
COMMAND="compile"

while [[ $# -gt 0 ]]; do
    case $1 in
        setup|compile|clean|clean-all|test|shell|help)
            COMMAND=$1
            shift
            ;;
        --skip-torch)
            SKIP_TORCH="true"
            shift
            ;;
        --skip-onnx)
            SKIP_ONNX="true"
            shift
            ;;
        --debug)
            DEBUG_MODE="true"
            shift
            ;;
        --no-auto-setup)
            AUTO_SETUP="false"
            shift
            ;;
        *)
            error "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Main script logic
detect_os

case "$COMMAND" in
    setup)
        check_dependencies
        setup_dependencies
        ;;
    compile)
        check_dependencies
        compile
        ;;
    clean)
        clean
        ;;
    clean-all)
        clean_all
        ;;
    test)
        check_dependencies
        run_tests
        ;;
    shell)
        check_dependencies
        start_shell
        ;;
    help)
        usage
        ;;
    *)
        error "Unknown command: $COMMAND"
        usage
        exit 1
        ;;
esac
