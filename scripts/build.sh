#!/bin/bash

# SynapNIF Build Script
# Comprehensive build and clean operations for SynapNIF

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

usage() {
    echo "Usage: $0 [COMMAND]"
    echo ""
    echo "Commands:"
    echo "  compile         - Compile the project (default)"
    echo "  clean           - Clean build artifacts"
    echo "  clean-objects   - Clean only object files from source directory"
    echo "  clean-all       - Clean everything including dependencies"
    echo "  test            - Run tests"
    echo "  examples        - Run example applications"
    echo "  help            - Show this help message"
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

compile() {
    log "Compiling SynapNIF..."
    cd "$PROJECT_ROOT"
    rebar3 compile
    success "Compilation completed successfully"
}

clean() {
    log "Cleaning build artifacts..."
    cd "$PROJECT_ROOT"
    rebar3 clean
    "$SCRIPT_DIR/clean_objects.sh"
    success "Clean completed"
}

clean_objects() {
    log "Cleaning object files from source directory..."
    "$SCRIPT_DIR/clean_objects.sh"
    success "Object files cleaned"
}

clean_all() {
    log "Cleaning everything..."
    cd "$PROJECT_ROOT"
    rebar3 clean
    rm -rf _build
    rm -f c_src/*.o c_src/*.d
    rm -f priv/*.so
    success "Full clean completed"
}

run_tests() {
    log "Running tests..."
    cd "$PROJECT_ROOT"
    rebar3 eunit
    success "Tests completed"
}

run_examples() {
    log "Running examples..."
    cd "$PROJECT_ROOT"
    ./examples.sh
}

# Main script logic
case "${1:-compile}" in
    compile)
        compile
        ;;
    clean)
        clean
        ;;
    clean-objects)
        clean_objects
        ;;
    clean-all)
        clean_all
        ;;
    test)
        run_tests
        ;;
    examples)
        run_examples
        ;;
    help)
        usage
        ;;
    *)
        error "Unknown command: $1"
        usage
        exit 1
        ;;
esac
