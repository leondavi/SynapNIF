#!/bin/bash

# SynapNIF Examples Runner
# Interactive menu and direct execution script for all SynapNIF examples

set -e  # Exit on error

# Check for quiet mode (suppress ONNX warnings by redirecting stderr)
QUIET_MODE=false
if [[ "$1" == "--quiet" || "$1" == "-q" ]]; then
    QUIET_MODE=true
    shift
fi

# Suppress ONNX schema registration warnings
export ORT_LOGGING_LEVEL=3  # ERROR level only
export ONNX_ML_TOOLS_ROOT=""
export GLOG_minloglevel=3

# Ensure bash is used for associative arrays
if [ -z "$BASH_VERSION" ]; then
    exec bash "$0" "$@"
fi

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$SCRIPT_DIR"

# Logging function
log() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1" >&2
}

warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

info() {
    echo -e "${CYAN}[INFO]${NC} $1"
}

# Check if rebar3 is available
check_dependencies() {
    echo "Checking dependencies..."
    if ! command -v rebar3 &> /dev/null; then
        error "rebar3 is not installed or not in PATH"
        error "Please install rebar3: https://rebar3.org/"
        exit 1
    fi
    
    if ! command -v erl &> /dev/null; then
        error "Erlang/OTP is not installed or not in PATH"
        error "Please install Erlang/OTP: https://www.erlang.org/"
        exit 1
    fi
    echo "Dependencies check passed"
}

# Build the project if needed
build_project() {
    info "Building SynapNIF project..."
    cd "$PROJECT_ROOT"
    
    set +e  # Don't exit on error for build
    rebar3 compile
    local build_result=$?
    set -e  # Re-enable exit on error
    
    if [[ $build_result -eq 0 ]]; then
        log "Project built successfully"
        return 0
    else
        error "Failed to build the project"
        warn "You may need to fix compilation errors or install dependencies"
        warn "See the installation guide: docs/installation.md"
        return 1
    fi
}

# Function to run an Erlang example
run_example() {
    local module="$1"
    local function="$2"
    local description="$3"
    
    log "Running: $description"
    info "Module: $module, Function: $function"
    
    cd "$PROJECT_ROOT"
    
    # Create temporary Erlang script
    local temp_script="/tmp/synapnif_example_$$.erl"
    cat > "$temp_script" << EOF
#!/usr/bin/env escript

main(_) ->
    code:add_pathz("_build/default/lib/synapnif/ebin"),
    code:add_pathz("_build/default/lib/*/ebin"),
    code:add_pathz("examples"),
    
    io:format("~n=== SynapNIF Example: $description ===~n"),
    io:format("Module: $module~n"),
    io:format("Function: $function~n"),
    io:format("Time: ~s~n~n", [calendar:system_time_to_rfc3339(erlang:system_time(second))]),
    
    try
        case code:which($module) of
            non_existing ->
                io:format("~n=== Module not found ===~n"),
                io:format("Module '$module' is not compiled or not in path.~n"),
                io:format("Please run: rebar3 compile~n"),
                halt(1);
            _ ->
                Result = $module:$function(),
                io:format("~n=== Example completed successfully ===~n"),
                io:format("Result: ~p~n", [Result])
        end
    catch
        Class:Reason:Stacktrace ->
            io:format("~n=== Example failed ===~n"),
            io:format("Error: ~p:~p~n", [Class, Reason]),
            io:format("Stacktrace: ~p~n", [Stacktrace]),
            halt(1)
    end.
EOF
    
    # Make script executable and run it
    chmod +x "$temp_script"
    
    # Run with or without stderr suppression based on quiet mode
    if [[ "$QUIET_MODE" == "true" ]]; then
        if escript "$temp_script" 2>/dev/null; then
            log "Example '$description' completed successfully"
        else
            error "Example '$description' failed"
            rm -f "$temp_script"
            return 1
        fi
    else
        if escript "$temp_script"; then
            log "Example '$description' completed successfully"
        else
            error "Example '$description' failed"
            rm -f "$temp_script"
            return 1
        fi
    fi
    
    rm -f "$temp_script"
}

# Define all available examples using regular arrays for compatibility
EXAMPLE_NAMES=(
    "simple_torch" "simple_onnx" "mnist_onnx" "mnist_torch" "tensor_operations" "tensor_compare"
    "torch_tensor" "torch_operations" "onnx_tensor" "onnx_operations" 
    "backend_compare" "benchmark"
    "dqn_cartpole" "ppo_lunar" "a3c_atari" "multi_agent" "curriculum"
    "bert_sentiment" "gpt_generation" "transformer_translation" 
    "vision_transformer" "bert_qa" "custom_transformer"
)

EXAMPLE_MODULES=(
    "simple_torch:run" "simple_onnx:run" "mnist_onnx_example:run" "mnist_torch_example:run" "tensor_operations:run" "tensor_operations:compare_backends"
    "torch_example:simple_tensor_example" "torch_example:tensor_operations_example"
    "onnx_example:simple_tensor_example" "onnx_example:tensor_operations_example"
    "common_example:compare_backends" "common_example:benchmark_tensors"
    "rl_examples:dqn_cartpole" "rl_examples:ppo_lunar_lander" "rl_examples:a3c_atari"
    "rl_examples:multi_agent_cooperation" "rl_examples:curriculum_learning_example"
    "transformer_examples:bert_sentiment_analysis" "transformer_examples:gpt_text_generation"
    "transformer_examples:transformer_translation" "transformer_examples:vision_transformer_classification"
    "transformer_examples:bert_question_answering" "transformer_examples:custom_transformer_architecture"
)

EXAMPLE_DESCRIPTIONS=(
    "Simple PyTorch tensor operations" "Simple ONNX tensor operations"
    "MNIST digit classification with real ONNX model" "MNIST digit classification with PyTorch tensors"
    "Advanced tensor operations comparison" "Compare PyTorch and ONNX tensor operations"
    "PyTorch tensor creation and manipulation" "PyTorch tensor mathematical operations"
    "ONNX tensor creation and manipulation" "ONNX tensor mathematical operations"
    "Compare PyTorch and ONNX backends" "Benchmark tensor operations across backends"
    "Deep Q-Network training on CartPole environment" "PPO training on Lunar Lander environment"
    "A3C training on Atari games" "Multi-agent cooperation training" "Curriculum learning example"
    "BERT fine-tuning for sentiment analysis" "GPT text generation example"
    "Transformer model for translation" "Vision Transformer for image classification"
    "BERT fine-tuning for question answering" "Custom transformer architecture example"
)

# Function to display the main menu
show_menu() {
    echo
    echo -e "${BLUE}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║                        SynapNIF Examples                    ║${NC}"
    echo -e "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo
    echo -e "${CYAN}Basic Examples:${NC}"
    echo "  1) simple_torch          - Simple PyTorch tensor operations"
    echo "  2) simple_onnx           - Simple ONNX tensor operations"
    echo "  3) mnist_onnx            - MNIST digit classification with real ONNX model"
    echo "  4) mnist_torch           - MNIST digit classification with PyTorch tensors"
    echo "  5) tensor_operations     - Advanced tensor operations comparison"
    echo "  6) tensor_compare        - Compare PyTorch and ONNX tensor operations"
    echo
    echo -e "${CYAN}Backend Examples:${NC}"
    echo "  7) torch_tensor          - PyTorch tensor creation and manipulation"
    echo "  8) torch_operations      - PyTorch tensor mathematical operations"
    echo "  9) onnx_tensor           - ONNX tensor creation and manipulation"
    echo " 10) onnx_operations       - ONNX tensor mathematical operations"
    echo " 11) backend_compare       - Compare PyTorch and ONNX backends"
    echo " 12) benchmark             - Benchmark tensor operations across backends"
    echo
    echo -e "${CYAN}Reinforcement Learning Examples:${NC}"
    echo " 13) dqn_cartpole          - Deep Q-Network training on CartPole"
    echo " 14) ppo_lunar             - PPO training on Lunar Lander"
    echo " 15) a3c_atari             - A3C training on Atari games"
    echo " 16) multi_agent           - Multi-agent cooperation training"
    echo " 17) curriculum            - Curriculum learning example"
    echo
    echo -e "${CYAN}Transformer Examples:${NC}"
    echo " 18) bert_sentiment        - BERT fine-tuning for sentiment analysis"
    echo " 19) gpt_generation        - GPT text generation example"
    echo " 20) transformer_translation - Transformer model for translation"
    echo " 21) vision_transformer    - Vision Transformer for image classification"
    echo " 22) bert_qa               - BERT fine-tuning for question answering"
    echo " 23) custom_transformer    - Custom transformer architecture example"
    echo
    echo -e "${YELLOW}Special Options:${NC}"
    echo " 24) all_basic             - Run all basic examples"
    echo " 25) all_rl                - Run all reinforcement learning examples"
    echo " 26) all_transformer       - Run all transformer examples"
    echo " 27) build                 - Build the project only"
    echo "  0) exit                  - Exit the program"
    echo
    echo -e "${CYAN}💡 Tip: You can also run examples directly from command line:${NC}"
    echo "   $0 12                   # Same as selecting option 12"
    echo "   $0 dqn_cartpole        # Run by name directly"
    echo "   $0 all_rl             # Run all RL examples"
    echo "   $0 --quiet 4           # Run example 4 without warnings"
    echo "   $0 -q mnist_torch      # Run MNIST PyTorch example quietly"
    echo
}

# Function to get example name by number
get_example_by_number() {
    case $1 in
        1) echo "simple_torch" ;;
        2) echo "simple_onnx" ;;
        3) echo "mnist_onnx" ;;
        4) echo "mnist_torch" ;;
        5) echo "tensor_operations" ;;
        6) echo "tensor_compare" ;;
        7) echo "torch_tensor" ;;
        8) echo "torch_operations" ;;
        9) echo "onnx_tensor" ;;
        10) echo "onnx_operations" ;;
        11) echo "backend_compare" ;;
        12) echo "benchmark" ;;
        12) echo "benchmark" ;;
        13) echo "dqn_cartpole" ;;
        14) echo "ppo_lunar" ;;
        15) echo "a3c_atari" ;;
        16) echo "multi_agent" ;;
        17) echo "curriculum" ;;
        18) echo "bert_sentiment" ;;
        19) echo "gpt_generation" ;;
        20) echo "transformer_translation" ;;
        21) echo "vision_transformer" ;;
        22) echo "bert_qa" ;;
        23) echo "custom_transformer" ;;
        24) echo "all_basic" ;;
        25) echo "all_rl" ;;
        26) echo "all_transformer" ;;
        27) echo "build" ;;
        0) echo "exit" ;;
        *) echo "" ;;
    esac
}

# Function to resolve input to example name (accepts numbers or names)
resolve_example_input() {
    local input="$1"
    
    # Check if input is a number
    if [[ "$input" =~ ^[0-9]+$ ]]; then
        # It's a number, get the example name
        get_example_by_number "$input"
    else
        # It's a string, check if it's a valid example name
        local example_info
        example_info=$(get_example_info "$input")
        if [[ $? -eq 0 ]] || [[ "$input" =~ ^(all_|build|exit)$ ]]; then
            echo "$input"
        else
            echo ""
        fi
    fi
}

# Function to get example info by name
get_example_info() {
    local example_name="$1"
    local i=0
    for name in "${EXAMPLE_NAMES[@]}"; do
        if [[ "$name" == "$example_name" ]]; then
            echo "${EXAMPLE_MODULES[$i]}|${EXAMPLE_DESCRIPTIONS[$i]}"
            return 0
        fi
        ((i++))
    done
    return 1
}

# Function to run multiple examples
run_example_group() {
    local group="$1"
    case $group in
        "all_basic")
            log "Running all basic examples..."
            for example in simple_torch simple_onnx mnist_onnx tensor_operations tensor_compare torch_tensor torch_operations onnx_tensor onnx_operations backend_compare benchmark; do
                run_single_example "$example"
            done
            ;;
        "all_rl")
            log "Running all reinforcement learning examples..."
            for example in dqn_cartpole ppo_lunar a3c_atari multi_agent curriculum; do
                run_single_example "$example"
            done
            ;;
        "all_transformer")
            log "Running all transformer examples..."
            for example in bert_sentiment gpt_generation transformer_translation vision_transformer bert_qa custom_transformer; do
                run_single_example "$example"
            done
            ;;
    esac
}

# Function to run a single example
run_single_example() {
    local example_name="$1"
    
    if [[ "$example_name" == "build" ]]; then
        build_project
        return
    fi
    
    if [[ "$example_name" == "exit" ]]; then
        log "Goodbye!"
        exit 0
    fi
    
    if [[ "$example_name" =~ ^all_ ]]; then
        run_example_group "$example_name"
        return
    fi
    
    local example_info
    example_info=$(get_example_info "$example_name")
    if [[ $? -ne 0 ]]; then
        error "Unknown example: $example_name"
        return 1
    fi
    
    local module_function="${example_info%|*}"
    local description="${example_info#*|}"
    local module="${module_function%:*}"
    local function="${module_function#*:}"
    
    run_example "$module" "$function" "$description"
}

# Function to list all available examples
list_examples() {
    echo -e "${CYAN}Available examples:${NC}"
    local i=0
    for name in "${EXAMPLE_NAMES[@]}"; do
        echo "  $name - ${EXAMPLE_DESCRIPTIONS[$i]}"
        ((i++))
    done
}

# Function to show usage
show_usage() {
    echo "Usage: $0 [EXAMPLE_NUMBER|EXAMPLE_NAME]"
    echo
    echo "If no argument is provided, an interactive menu will be shown."
    echo
    echo "You can specify examples by:"
    echo "  NUMBER (1-26): Use the menu numbers"
    echo "  NAME: Use the example names directly"
    echo
    echo "Examples by number:"
    echo "  $0 11                    # Run DQN CartPole (option 11)"
    echo "  $0 16                    # Run BERT sentiment analysis (option 16)"
    echo "  $0 22                    # Run all basic examples (option 22)"
    echo
    echo "Examples by name:"
    echo "  $0 dqn_cartpole         # Run DQN CartPole directly"
    echo "  $0 bert_sentiment       # Run BERT sentiment analysis directly"
    echo "  $0 all_rl              # Run all RL examples directly"
    echo
    echo "Available examples:"
    list_examples
    echo
    echo "Special commands:"
    echo "  all_basic      - Run all basic examples"
    echo "  all_rl         - Run all reinforcement learning examples"
    echo "  all_transformer - Run all transformer examples"
    echo "  build          - Build the project only"
    echo "  list           - List all available examples"
    echo "  help           - Show this help message"
}

# Main execution logic
main() {
    # Check dependencies first
    check_dependencies
    
    # If no arguments, show interactive menu
    if [[ $# -eq 0 ]]; then
        while true; do
            show_menu
            echo -n "Please select an option (0-27) or enter example name: "
            read -r choice
            
            # Try to resolve the input (could be number or name)
            example_name=$(resolve_example_input "$choice")
            if [[ -n "$example_name" ]]; then
                if [[ "$example_name" == "exit" ]]; then
                    log "Goodbye!"
                    exit 0
                fi
                echo
                if [[ "$example_name" == "build" ]]; then
                    build_project
                else
                    run_single_example "$example_name"
                fi
                echo
                echo -n "Press Enter to continue..."
                read -r
            else
                error "Invalid option: $choice"
                info "Please enter a number (0-27) or a valid example name"
                echo -n "Press Enter to continue..."
                read -r
            fi
        done
    else
        # Handle command line arguments
        case "$1" in
            help|--help|-h)
                show_usage
                ;;
            list|--list|-l)
                list_examples
                ;;
            build)
                if build_project; then
                    log "Build completed successfully"
                else
                    error "Build failed. Please check the error messages above."
                fi
                ;;
            *)
                # Try to resolve the input (number or name) to an example
                example_name=$(resolve_example_input "$1")
                if [[ -n "$example_name" ]]; then
                    if [[ "$example_name" == "exit" ]]; then
                        log "Goodbye!"
                        exit 0
                    elif [[ "$example_name" == "build" ]]; then
                        if build_project; then
                            log "Build completed successfully"
                        else
                            error "Build failed. Please check the error messages above."
                        fi
                    else
                        run_single_example "$example_name"
                    fi
                else
                    error "Unknown example: $1"
                    echo
                    info "Use a number (1-26), example name, or special command:"
                    info "Numbers: 1-21 for specific examples, 22-25 for special options"
                    info "Names: simple_torch, dqn_cartpole, bert_sentiment, etc."
                    info "Special: all_basic, all_rl, all_transformer, build, list, help"
                    echo
                    show_usage
                    exit 1
                fi
                ;;
        esac
    fi
}

# Handle script interruption
trap 'echo; warn "Script interrupted by user"; exit 130' INT

# Run main function
main "$@"
