# PyTorch NIF Documentation

## Overview

The PyTorch NIF module (`synap_torch_nif`) provides direct bindings to PyTorch's LibTorch C++ API, enabling training and inference of deep learning models from Erlang.

## Architecture

### Dirty NIF Operations

All compute-intensive operations use `ERL_NIF_DIRTY_JOB_CPU_BOUND` to prevent blocking the Erlang scheduler:

```cpp
{"train", 5, train_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
{"predict", 2, predict_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
{"create_tensor_from_list", 2, create_tensor_from_list_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
```

### Resource Management

PyTorch objects are managed through NIF resources:

- `TorchModelResource`: Holds `torch::jit::script::Module`
- `TorchTensorResource`: Holds `torch::Tensor`

Resources are automatically cleaned up when garbage collected.

### Async Message Passing

For long-running operations, the NIF uses explicit threading with message passing:

```cpp
// C++ side - send result back to Erlang
ErlNifEnv* msg_env = enif_alloc_env();
ERL_NIF_TERM result_msg = enif_make_tuple4(msg_env,
    enif_make_atom(msg_env, "torch_nif"),
    enif_make_atom(msg_env, "train_result"),
    enif_make_double(msg_env, final_loss),
    enif_make_long(msg_env, duration.count())
);
enif_send(nullptr, &data->pid, msg_env, result_msg);
```

```erlang
% Erlang side - receive result
receive
    {torch_nif, train_result, FinalLoss, Duration} ->
        {ok, FinalLoss, Duration};
    {torch_nif, train_error, Error} ->
        {error, Error}
after 120000 ->
    {error, <<"Training timeout">>}
end
```

## Core Functions

### Model Management

```erlang
% Load a TorchScript model
{ok, ModelRef} = synap_torch_nif:load_model(<<"model.pt">>).

% Get model information
{ok, Info} = synap_torch_nif:get_model_info(ModelRef).

% Unload model
ok = synap_torch_nif:unload_model(ModelRef).
```

### Tensor Operations

```erlang
% Create tensor from data
Data = [1.0, 2.0, 3.0, 4.0],
Shape = [2, 2],
{ok, Tensor} = synap_torch_nif:create_tensor_from_list(Data, Shape).

% Get tensor properties
{ok, [2, 2]} = synap_torch_nif:tensor_shape(Tensor).
{ok, Data} = synap_torch_nif:tensor_data(Tensor).
```

### Training

```erlang
% Train model with SGD optimizer
ModelRef = ...,
InputTensor = ...,
TargetTensor = ...,
LearningRate = 0.001,
Epochs = 100,

% Async training - returns immediately, sends result as message
ok = synap_torch_nif:train(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs).

% Wait for result
receive
    {torch_nif, train_result, FinalLoss, Duration} ->
        io:format("Training completed: Loss=~f, Time=~pμs~n", [FinalLoss, Duration])
end.
```

### Inference

```erlang
% Set model to evaluation mode
ok = synap_torch_nif:set_training_mode(ModelRef, false),

% Run prediction
ok = synap_torch_nif:predict(ModelRef, InputTensor),

% Wait for result
receive
    {torch_nif, predict_result, OutputTensor, Duration} ->
        {ok, OutputTensor, Duration}
end.
```

### Checkpoint Management

```erlang
% Save checkpoint
ok = synap_torch_nif:save_checkpoint(ModelRef, <<"checkpoint.pt">>).

% Load checkpoint
ok = synap_torch_nif:load_checkpoint(ModelRef, <<"checkpoint.pt">>).

% Load from binary data
{ok, Data} = file:read_file("checkpoint.pt"),
ok = synap_torch_nif:load_checkpoint_from_binary(ModelRef, Data).
```

## Extended Functions (New)

### Reinforcement Learning Support

```erlang
% DQN (Deep Q-Network) operations
{ok, QValues} = synap_torch_nif:dqn_forward(ModelRef, StateTensor),
{ok, Action} = synap_torch_nif:epsilon_greedy_action(QValues, Epsilon),
ok = synap_torch_nif:dqn_train_step(ModelRef, Experience, Gamma, TargetModel).

% Policy Gradient methods
{ok, {ActionProbs, Value}} = synap_torch_nif:actor_critic_forward(ModelRef, StateTensor),
ok = synap_torch_nif:ppo_train_step(ModelRef, Trajectories, ClipRatio).

% Experience replay
{ok, ReplayRef} = synap_torch_nif:create_replay_buffer(Capacity),
ok = synap_torch_nif:add_experience(ReplayRef, State, Action, Reward, NextState, Done),
{ok, Batch} = synap_torch_nif:sample_batch(ReplayRef, BatchSize).
```

### Transformer Support

```erlang
% Attention mechanisms
{ok, AttentionOutput} = synap_torch_nif:multi_head_attention(
    ModelRef, Query, Key, Value, NumHeads, DropoutRate),

% Positional encoding
{ok, EncodedTensor} = synap_torch_nif:add_positional_encoding(
    InputTensor, MaxSeqLen, ModelDim),

% BERT-style operations
{ok, {Logits, PooledOutput}} = synap_torch_nif:bert_forward(
    ModelRef, InputIds, AttentionMask, TokenTypeIds),

% GPT-style generation
{ok, GeneratedTokens} = synap_torch_nif:gpt_generate(
    ModelRef, InputIds, MaxLength, Temperature, TopK).
```

### Advanced Tensor Operations

```erlang
% Convolution operations
{ok, ConvOutput} = synap_torch_nif:conv2d(
    InputTensor, WeightTensor, Stride, Padding),

% Normalization
{ok, NormOutput} = synap_torch_nif:batch_norm(
    InputTensor, RunningMean, RunningVar, Weight, Bias, Training),

% Activation functions
{ok, ReluOutput} = synap_torch_nif:relu(InputTensor),
{ok, SigmoidOutput} = synap_torch_nif:sigmoid(InputTensor),
{ok, TanhOutput} = synap_torch_nif:tanh(InputTensor).
```

## Error Handling

All functions return `{ok, Result}` or `{error, Reason}`:

```erlang
case synap_torch_nif:load_model(ModelPath) of
    {ok, ModelRef} ->
        % Success
        proceed_with_model(ModelRef);
    {error, Reason} ->
        % Handle error
        io:format("Failed to load model: ~s~n", [Reason])
end.
```

## Performance Considerations

- **Dirty NIFs**: All heavy computations run on dirty scheduler threads
- **Memory Management**: C++ RAII ensures proper cleanup
- **Async Operations**: Long-running tasks don't block the VM
- **Batch Processing**: Process multiple samples together for efficiency

## Thread Safety

- Each NIF operation gets its own thread and environment
- Resources are protected by NIF resource management
- Message passing ensures thread-safe communication

## Examples

See [PyTorch Examples](../examples/pytorch/) for complete usage examples.
