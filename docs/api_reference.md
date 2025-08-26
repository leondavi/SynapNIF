# SynapNIF API Reference

## Overview

This document provides a complete reference for all SynapNIF APIs, including PyTorch and ONNX bindings, state machine interfaces, and utility functions.

## Module Structure

```
synapnif/
├── src/
│   ├── synapnif.erl           % Main unified interface
│   ├── synap_torch_nif.erl    % PyTorch NIF bindings
│   ├── synap_onnx_nif.erl     % ONNX NIF bindings  
│   ├── ml_train_statem.erl    % Training state machine
│   ├── ml_predict_statem.erl  % Prediction state machine
│   └── ...
├── c_src/
│   ├── synap_torch_nif.cpp    % PyTorch C++ implementation
│   ├── synap_onnx_nif.cpp     % ONNX C++ implementation
│   └── ...
└── examples/
    ├── rl_examples.erl        % Reinforcement learning examples
    ├── transformer_examples.erl % Transformer examples
    └── ...
```

## Core Modules

### synapnif

The main unified interface module providing high-level APIs for both PyTorch and ONNX backends.

#### Model Management

```erlang
%% Load model from file
-spec load_model(Backend :: torch | onnx, ModelPath :: binary()) -> 
    {ok, reference()} | {error, binary()}.

%% Load model asynchronously  
-spec load_model_async(Backend :: torch | onnx, ModelPath :: binary()) -> 
    {ok, reference()} | {error, binary()}.

%% Unload model and free resources
-spec unload_model(ModelRef :: reference()) -> ok | {error, binary()}.

%% Get model information
-spec get_model_info(ModelRef :: reference()) -> 
    {ok, map()} | {error, binary()}.
```

#### Prediction

```erlang
%% Synchronous prediction
-spec predict(ModelRef :: reference(), InputTensor :: reference()) -> 
    {ok, reference()} | {error, binary()}.

%% Asynchronous prediction with timing
-spec predict_async(ModelRef :: reference(), InputTensor :: reference()) -> 
    {ok, reference(), integer()} | {error, binary()}.
```

#### Tensor Operations

```erlang
%% Create tensor from data and shape
-spec create_tensor(Backend :: torch | onnx, Shape :: list()) -> 
    {ok, reference()} | {error, binary()}.

%% Create tensor asynchronously
-spec create_tensor_async(Backend :: torch | onnx, Shape :: list()) -> 
    {ok, reference(), integer()} | {error, binary()}.

%% Get tensor properties
-spec tensor_shape(TensorRef :: reference()) -> 
    {ok, list()} | {error, binary()}.

-spec tensor_data(TensorRef :: reference()) -> 
    {ok, list()} | {error, binary()}.

%% Tensor arithmetic
-spec tensor_add(TensorA :: reference(), TensorB :: reference()) -> 
    {ok, reference()} | {error, binary()}.

-spec tensor_mul(TensorA :: reference(), TensorB :: reference()) -> 
    {ok, reference()} | {error, binary()}.

-spec tensor_div(TensorA :: reference(), TensorB :: reference()) -> 
    {ok, reference()} | {error, binary()}.

-spec tensor_sub(TensorA :: reference(), TensorB :: reference()) -> 
    {ok, reference()} | {error, binary()}.
```

#### Activation Functions

```erlang
%% Apply activation functions
-spec relu(Tensor :: reference()) -> {ok, reference()} | {error, binary()}.
-spec sigmoid(Tensor :: reference()) -> {ok, reference()} | {error, binary()}.
-spec tanh(Tensor :: reference()) -> {ok, reference()} | {error, binary()}.
-spec softmax(Tensor :: reference()) -> {ok, reference()} | {error, binary()}.
```

#### Neural Network Operations

```erlang
%% 2D Convolution
-spec conv2d(Input :: reference(), Weight :: reference(), 
             Stride :: list(), Padding :: list()) -> 
    {ok, reference()} | {error, binary()}.

%% Batch normalization
-spec batch_norm(Input :: reference(), RunningMean :: reference(), 
                 RunningVar :: reference(), Weight :: reference(), 
                 Training :: boolean()) -> 
    {ok, reference()} | {error, binary()}.

%% Linear transformation
-spec linear(Input :: reference(), Weight :: reference(), 
             Bias :: reference()) -> 
    {ok, reference()} | {error, binary()}.

%% Dropout regularization
-spec dropout(Input :: reference(), DropoutRate :: float()) -> 
    {ok, reference()} | {error, binary()}.
```

#### Reinforcement Learning

```erlang
%% DQN operations
-spec dqn_forward(ModelRef :: reference(), StateTensor :: reference()) -> 
    {ok, reference()} | {error, binary()}.

-spec epsilon_greedy_action(QValues :: reference(), Epsilon :: float()) -> 
    {ok, integer()} | {error, binary()}.

-spec dqn_train_step(ModelRef :: reference(), Experience :: list(), 
                     Gamma :: float(), TargetModel :: reference()) -> 
    ok | {error, binary()}.

%% Policy gradient methods
-spec actor_critic_forward(ModelRef :: reference(), StateTensor :: reference()) -> 
    {ok, {reference(), reference()}} | {error, binary()}.

-spec ppo_train_step(ModelRef :: reference(), Trajectories :: list(), 
                     ClipRatio :: float()) -> 
    ok | {error, binary()}.

%% Experience replay
-spec create_replay_buffer(Capacity :: integer()) -> 
    {ok, reference()} | {error, binary()}.

-spec add_experience(ReplayBuffer :: reference(), State :: reference(), 
                     Action :: integer(), Reward :: float(), 
                     NextState :: reference(), Done :: boolean()) -> 
    ok | {error, binary()}.

-spec sample_batch(ReplayBuffer :: reference(), BatchSize :: integer()) -> 
    {ok, list()} | {error, binary()}.
```

#### Transformer Operations

```erlang
%% Multi-head attention
-spec multi_head_attention(Query :: reference(), Key :: reference(), 
                           Value :: reference(), NumHeads :: integer()) -> 
    {ok, reference()} | {error, binary()}.

%% Positional encoding
-spec add_positional_encoding(InputTensor :: reference(), 
                              MaxSeqLen :: integer(), ModelDim :: integer()) -> 
    {ok, reference()} | {error, binary()}.

%% Pre-trained model operations
-spec bert_forward(ModelRef :: reference(), InputIds :: reference(), 
                   AttentionMask :: reference(), TokenTypeIds :: reference()) -> 
    {ok, {reference(), reference()}} | {error, binary()}.

-spec gpt_forward(ModelRef :: reference(), InputIds :: reference()) -> 
    {ok, reference()} | {error, binary()}.

-spec gpt_generate(ModelRef :: reference(), InputIds :: reference(), 
                   MaxLength :: integer(), Temperature :: float(), 
                   TopK :: integer()) -> 
    {ok, reference()} | {error, binary()}.

%% Layer normalization
-spec layer_norm(Input :: reference(), NormParams :: reference()) -> 
    {ok, reference()} | {error, binary()}.
```

#### Advanced Tensor Operations

```erlang
%% Tensor manipulation
-spec concat_tensors(Tensors :: list(), Dim :: integer()) -> 
    {ok, reference()} | {error, binary()}.

-spec expand_tensor(Tensor :: reference(), NewShape :: list()) -> 
    {ok, reference()} | {error, binary()}.

-spec select_tensor(Tensor :: reference(), Dim :: integer(), Index :: integer()) -> 
    {ok, reference()} | {error, binary()}.
```

### ml_train_statem

Training state machine for managing ML model training workflows.

#### State Machine API

```erlang
%% Start training state machine
-spec start_link(Backend :: torch | onnx) -> 
    {ok, pid()} | {error, term()}.

-spec start_link(Backend :: torch | onnx, Options :: map()) -> 
    {ok, pid()} | {error, term()}.

%% Stop state machine
-spec stop(StateMachine :: pid()) -> ok.
```

#### Model Management

```erlang
%% Load model for training
-spec load_model(StateMachine :: pid(), ModelPath :: binary()) -> 
    {ok, reference()} | {error, term()}.

%% Save model checkpoint
-spec save_checkpoint(StateMachine :: pid(), CheckpointPath :: binary()) -> 
    ok | {error, term()}.

%% Load from checkpoint
-spec load_checkpoint(StateMachine :: pid(), CheckpointPath :: binary()) -> 
    ok | {error, term()}.

%% Get model information
-spec get_model_info(StateMachine :: pid()) -> 
    {ok, map()} | {error, term()}.
```

#### Training Operations

```erlang
%% Train model
-spec train(StateMachine :: pid(), InputData :: reference(), 
            TargetData :: reference(), TrainingParams :: map()) -> 
    {ok, float()} | {error, term()}.

%% Set training parameters
-spec set_training_params(StateMachine :: pid(), Params :: map()) -> 
    ok | {error, term()}.
```

#### Reinforcement Learning Training

```erlang
%% Create RL models
-spec create_dqn_model(StateMachine :: pid(), Config :: map()) -> 
    {ok, reference()} | {error, term()}.

-spec create_ppo_model(StateMachine :: pid(), Config :: map()) -> 
    {ok, reference()} | {error, term()}.

-spec create_a3c_model(StateMachine :: pid(), Config :: map()) -> 
    {ok, reference()} | {error, term()}.

%% RL training operations
-spec dqn_train_step(StateMachine :: pid(), TargetModel :: reference(), 
                     Experience :: list(), Gamma :: float()) -> 
    ok | {error, term()}.

-spec ppo_train_step(StateMachine :: pid(), Trajectories :: list(), 
                     ClipRatio :: float()) -> 
    ok | {error, term()}.

-spec actor_critic_forward(StateMachine :: pid(), StateTensor :: reference()) -> 
    {ok, {reference(), reference()}} | {error, term()}.

%% Experience replay management
-spec create_replay_buffer(StateMachine :: pid(), Capacity :: integer()) -> 
    {ok, reference()} | {error, term()}.

-spec add_experience(StateMachine :: pid(), ReplayBuffer :: reference(), 
                     State :: reference(), Action :: integer(), Reward :: float(), 
                     NextState :: reference(), Done :: boolean()) -> 
    ok | {error, term()}.

-spec sample_batch(StateMachine :: pid(), ReplayBuffer :: reference(), 
                   BatchSize :: integer()) -> 
    {ok, list()} | {error, term()}.
```

#### Transformer Training

```erlang
%% Create transformer models
-spec create_bert_model(StateMachine :: pid(), Config :: map()) -> 
    {ok, reference()} | {error, term()}.

-spec create_gpt_model(StateMachine :: pid(), Config :: map()) -> 
    {ok, reference()} | {error, term()}.

-spec create_transformer_model(StateMachine :: pid(), Config :: map()) -> 
    {ok, reference()} | {error, term()}.

%% Transformer forward passes
-spec bert_forward(StateMachine :: pid(), InputIds :: reference(), 
                   AttentionMask :: reference(), TokenTypeIds :: reference(), 
                   PositionIds :: reference()) -> 
    {ok, {reference(), reference()}} | {error, term()}.

-spec gpt_forward(StateMachine :: pid(), InputIds :: reference(), 
                  AttentionMask :: reference()) -> 
    {ok, reference()} | {error, term()}.

-spec multi_head_attention(StateMachine :: pid(), Query :: reference(), 
                           Key :: reference(), Value :: reference(), 
                           NumHeads :: integer()) -> 
    {ok, reference()} | {error, term()}.

-spec add_positional_encoding(StateMachine :: pid(), InputTensor :: reference(), 
                              MaxSeqLen :: integer(), ModelDim :: integer()) -> 
    {ok, reference()} | {error, term()}.
```

#### Advanced Tensor Operations

```erlang
%% Tensor operations through state machine
-spec tensor_add(StateMachine :: pid(), TensorA :: reference(), 
                 TensorB :: reference()) -> 
    {ok, reference()} | {error, term()}.

-spec tensor_mul(StateMachine :: pid(), TensorA :: reference(), 
                 TensorB :: reference()) -> 
    {ok, reference()} | {error, term()}.

-spec linear(StateMachine :: pid(), Input :: reference(), 
             Weight :: reference(), Bias :: reference()) -> 
    {ok, reference()} | {error, term()}.

-spec conv2d(StateMachine :: pid(), Input :: reference(), 
             Weight :: reference(), Stride :: list(), Padding :: list()) -> 
    {ok, reference()} | {error, term()}.

-spec batch_norm(StateMachine :: pid(), Input :: reference(), 
                 RunningMean :: reference(), RunningVar :: reference(), 
                 Weight :: reference(), Training :: boolean()) -> 
    {ok, reference()} | {error, term()}.

-spec layer_norm(StateMachine :: pid(), Input :: reference(), 
                 NormParams :: reference()) -> 
    {ok, reference()} | {error, term()}.
```

### ml_predict_statem

Prediction state machine for managing ML model inference workflows.

#### State Machine API

```erlang
%% Start prediction state machine
-spec start_link(Backend :: torch | onnx) -> 
    {ok, pid()} | {error, term()}.

%% Stop state machine
-spec stop(StateMachine :: pid()) -> ok.
```

#### Model Management

```erlang
%% Load model for prediction
-spec load_model(StateMachine :: pid(), ModelPath :: binary()) -> 
    {ok, reference()} | {error, term()}.

%% Get model information
-spec get_model_info(StateMachine :: pid()) -> 
    {ok, map()} | {error, term()}.
```

#### Prediction Operations

```erlang
%% Make prediction
-spec predict(StateMachine :: pid(), InputTensor :: reference()) -> 
    {ok, reference()} | {error, term()}.

%% Batch prediction
-spec predict_batch(StateMachine :: pid(), InputTensors :: list()) -> 
    {ok, list()} | {error, term()}.
```

## Configuration Maps

### DQN Configuration

```erlang
DQNConfig = #{
    type => dqn,
    state_dim => 4,               % State space dimensionality
    action_dim => 2,              % Action space dimensionality  
    hidden_layers => [128, 128],  % Hidden layer sizes
    learning_rate => 0.001,       % Learning rate
    epsilon_start => 1.0,         % Initial exploration rate
    epsilon_end => 0.01,          % Final exploration rate
    epsilon_decay => 0.995,       % Exploration decay rate
    gamma => 0.99,                % Discount factor
    target_update_freq => 100     % Target network update frequency
}.
```

### PPO Configuration

```erlang
PPOConfig = #{
    type => ppo,
    state_dim => 8,               % State space dimensionality
    action_dim => 4,              % Action space dimensionality
    hidden_layers => [64, 64],    % Hidden layer sizes
    learning_rate => 0.0003,      % Learning rate
    clip_ratio => 0.2,            % PPO clipping ratio
    value_coeff => 0.5,           % Value loss coefficient
    entropy_coeff => 0.01,        % Entropy bonus coefficient
    gae_lambda => 0.95,           % GAE lambda parameter
    gamma => 0.99                 % Discount factor
}.
```

### BERT Configuration

```erlang
BERTConfig = #{
    model_name => "bert-base-uncased",
    num_layers => 12,             % Number of transformer layers
    num_heads => 12,              % Number of attention heads
    model_dim => 768,             % Model dimensionality
    ff_dim => 3072,               % Feed-forward dimensionality
    vocab_size => 30522,          % Vocabulary size
    max_seq_len => 512,           % Maximum sequence length
    num_classes => 3              % Classification classes (if fine-tuning)
}.
```

### GPT Configuration

```erlang
GPTConfig = #{
    model_name => "gpt2",
    num_layers => 12,             % Number of transformer layers
    num_heads => 12,              % Number of attention heads
    model_dim => 768,             % Model dimensionality
    ff_dim => 3072,               % Feed-forward dimensionality
    vocab_size => 50257,          % Vocabulary size
    max_seq_len => 1024           % Maximum sequence length
}.
```

### Vision Transformer Configuration

```erlang
ViTConfig = #{
    type => vision_transformer,
    image_size => 224,            % Input image size
    patch_size => 16,             % Patch size
    num_classes => 1000,          % Number of classification classes
    model_dim => 768,             % Model dimensionality
    num_layers => 12,             % Number of transformer layers
    num_heads => 12,              % Number of attention heads
    ff_dim => 3072,               % Feed-forward dimensionality
    dropout_rate => 0.1           % Dropout rate
}.
```

## Error Handling

All SynapNIF functions return results in the standard Erlang format:

```erlang
% Success
{ok, Result}
{ok, Result, Duration}  % For async operations with timing

% Error
{error, Reason}
```

Common error reasons:

- `<<"Model not loaded">>` - Model hasn't been loaded
- `<<"Invalid tensor shape">>` - Tensor dimensions don't match
- `<<"CUDA out of memory">>` - GPU memory exhausted
- `<<"Operation timeout">>` - Async operation timed out
- `<<"PyTorch support not compiled">>` - PyTorch not available
- `<<"ONNX support not compiled">>` - ONNX Runtime not available

## Performance Guidelines

### Memory Management

- Models and tensors are automatically cleaned up by NIF resource management
- Large tensors should be explicitly freed when no longer needed
- Use batch processing for multiple predictions to improve efficiency

### Async Operations

- Use async operations for training and large model inference
- Set appropriate timeouts based on expected operation duration
- Consider system resources when running multiple async operations

### GPU Usage

- PyTorch operations automatically use GPU if available
- Monitor GPU memory usage with large models
- Use mixed precision training to reduce memory footprint

## Examples

See the `examples/` directory for complete working examples:

- `rl_examples.erl` - Reinforcement learning algorithms
- `transformer_examples.erl` - Transformer architectures
- `basic_examples.erl` - Basic tensor operations
- `training_examples.erl` - Model training workflows

## Debugging

### Enable Debug Logging

```erlang
% Set debug level
application:set_env(synapnif, debug_level, debug).

% Enable NIF debug output
application:set_env(synapnif, nif_debug, true).
```

### Check System Status

```erlang
% Get backend versions
synapnif:get_backend_versions().

% Test PyTorch functionality
synap_torch_nif:test_torch().

% Test ONNX functionality  
synap_onnx_nif:test_onnx().
```

### Monitor Performance

```erlang
% Async operations return timing information
{ok, Result, DurationMicroseconds} = synapnif:predict_async(Model, Input).

% Log memory usage
{memory, Memory} = erlang:process_info(self(), memory),
io:format("Process memory: ~p bytes~n", [Memory]).
```
