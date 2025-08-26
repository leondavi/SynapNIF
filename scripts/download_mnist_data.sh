#!/bin/bash

# Download MNIST ONNX model and test data
# This script downloads the MNIST model and sample data for ONNX examples

set -e  # Exit on any error

# Configuration
SYNAP_DATA_DIR="/tmp/synap_data"
MNIST_DIR="${SYNAP_DATA_DIR}/mnist"
MODEL_DIR="${MNIST_DIR}/model"
DATA_DIR="${MNIST_DIR}/data"

# GitHub raw URLs for ONNX MNIST model and data
GITHUB_BASE="https://github.com/onnx/models/raw/main/validated/vision/classification/mnist"
MODEL_URL="${GITHUB_BASE}/model/mnist-8.onnx"
INPUT_DATA_URL="${GITHUB_BASE}/test_data_set_0/input_0.pb"
OUTPUT_DATA_URL="${GITHUB_BASE}/test_data_set_0/output_0.pb"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check for required tools
check_dependencies() {
    print_status "Checking dependencies..."
    
    local missing_deps=()
    
    if ! command_exists curl && ! command_exists wget; then
        missing_deps+=("curl or wget")
    fi
    
    if [ ${#missing_deps[@]} -ne 0 ]; then
        print_error "Missing required dependencies: ${missing_deps[*]}"
        echo "Please install the missing dependencies and try again."
        exit 1
    fi
    
    print_success "All dependencies are available"
}

# Function to download a file
download_file() {
    local url="$1"
    local output_path="$2"
    local description="$3"
    
    print_status "Downloading $description..."
    
    # Create directory if it doesn't exist
    mkdir -p "$(dirname "$output_path")"
    
    # Try curl first, then wget
    if command_exists curl; then
        if curl -L -o "$output_path" "$url" --progress-bar; then
            print_success "Downloaded $description to $output_path"
            return 0
        else
            print_error "Failed to download $description with curl"
            return 1
        fi
    elif command_exists wget; then
        if wget -O "$output_path" "$url" --progress=bar:force; then
            print_success "Downloaded $description to $output_path"
            return 0
        else
            print_error "Failed to download $description with wget"
            return 1
        fi
    else
        print_error "No download tool available (curl or wget)"
        return 1
    fi
}

# Function to verify file size
verify_file() {
    local file_path="$1"
    local description="$2"
    local min_size="${3:-1000}"  # Minimum expected file size in bytes
    
    if [ ! -f "$file_path" ]; then
        print_error "$description not found at $file_path"
        return 1
    fi
    
    local file_size=$(stat -f%z "$file_path" 2>/dev/null || stat -c%s "$file_path" 2>/dev/null || echo "0")
    
    if [ "$file_size" -lt "$min_size" ]; then
        print_error "$description appears to be incomplete (size: $file_size bytes)"
        return 1
    fi
    
    print_success "$description verified (size: $file_size bytes)"
    return 0
}

# Create directory structure
create_directories() {
    print_status "Creating directory structure..."
    
    mkdir -p "$MODEL_DIR"
    mkdir -p "$DATA_DIR"
    
    print_success "Created directories:"
    echo "  - Model: $MODEL_DIR"
    echo "  - Data:  $DATA_DIR"
}

# Main download function
download_mnist_data() {
    print_status "Starting MNIST ONNX model and data download..."
    
    # Download ONNX model
    if ! download_file "$MODEL_URL" "$MODEL_DIR/mnist-8.onnx" "MNIST ONNX model"; then
        print_error "Failed to download ONNX model"
        exit 1
    fi
    
    # Download test input data
    if ! download_file "$INPUT_DATA_URL" "$DATA_DIR/input_0.pb" "MNIST test input data"; then
        print_error "Failed to download test input data"
        exit 1
    fi
    
    # Download expected output data
    if ! download_file "$OUTPUT_DATA_URL" "$DATA_DIR/output_0.pb" "MNIST expected output data"; then
        print_error "Failed to download expected output data"
        exit 1
    fi
}

# Verify downloads
verify_downloads() {
    print_status "Verifying downloaded files..."
    
    # Verify model file (ONNX models are typically > 10KB)
    if ! verify_file "$MODEL_DIR/mnist-8.onnx" "ONNX model" 10000; then
        exit 1
    fi
    
    # Verify input data (protobuf files are typically > 1KB)
    if ! verify_file "$DATA_DIR/input_0.pb" "Input data" 1000; then
        exit 1
    fi
    
    # Verify output data
    if ! verify_file "$DATA_DIR/output_0.pb" "Output data" 100; then
        exit 1
    fi
}

# Create info file
create_info_file() {
    local info_file="${MNIST_DIR}/README.txt"
    
    cat > "$info_file" << EOF
MNIST ONNX Model and Test Data
=============================

Downloaded: $(date)
Source: https://github.com/onnx/models/tree/main/validated/vision/classification/mnist

Files:
------
model/mnist-8.onnx          - MNIST digit classification model (ONNX format)
data/input_0.pb             - Test input data (28x28 grayscale image as protobuf)
data/output_0.pb            - Expected output data (classification probabilities)

Model Details:
--------------
- Input: 1x1x28x28 float32 tensor (batch_size=1, channels=1, height=28, width=28)
- Output: 1x10 float32 tensor (probabilities for digits 0-9)
- Framework: ONNX version 8
- Task: Handwritten digit classification (0-9)

Usage:
------
Use these files with the SynapNIF ONNX examples to test real model inference.
The input data represents a single 28x28 grayscale image of a handwritten digit.
The output contains the model's predicted probabilities for each digit class (0-9).

Path Information:
-----------------
Base directory: $MNIST_DIR
Model path: $MODEL_DIR/mnist-8.onnx
Input data: $DATA_DIR/input_0.pb
Output data: $DATA_DIR/output_0.pb
EOF

    print_success "Created info file: $info_file"
}

# Print usage information
print_usage() {
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  -h, --help     Show this help message"
    echo "  -f, --force    Force re-download even if files exist"
    echo "  -q, --quiet    Quiet mode (less output)"
    echo ""
    echo "This script downloads MNIST ONNX model and test data to:"
    echo "  $SYNAP_DATA_DIR"
}

# Parse command line arguments
FORCE_DOWNLOAD=false
QUIET_MODE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            print_usage
            exit 0
            ;;
        -f|--force)
            FORCE_DOWNLOAD=true
            shift
            ;;
        -q|--quiet)
            QUIET_MODE=true
            shift
            ;;
        *)
            print_error "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

# Main execution
main() {
    echo "============================================="
    echo "  MNIST ONNX Model and Data Downloader"
    echo "============================================="
    echo ""
    
    # Check if files already exist
    if [ "$FORCE_DOWNLOAD" = false ]; then
        if [ -f "$MODEL_DIR/mnist-8.onnx" ] && [ -f "$DATA_DIR/input_0.pb" ] && [ -f "$DATA_DIR/output_0.pb" ]; then
            print_warning "MNIST data already exists in $MNIST_DIR"
            echo "Use --force flag to re-download"
            exit 0
        fi
    fi
    
    check_dependencies
    create_directories
    download_mnist_data
    verify_downloads
    create_info_file
    
    echo ""
    print_success "MNIST ONNX model and data download completed!"
    echo ""
    echo "Files downloaded to:"
    echo "  📁 $MNIST_DIR"
    echo "  🤖 Model: mnist-8.onnx"
    echo "  📊 Input data: input_0.pb" 
    echo "  📈 Expected output: output_0.pb"
    echo ""
    echo "You can now use these files with the SynapNIF ONNX examples!"
}

# Run main function
main "$@"
