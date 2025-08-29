%%%-------------------------------------------------------------------
%%% @doc
%%% SynapNIF Main Module
%%% 
%%% This module provides a unified interface to both PyTorch and ONNX NIFs.
%%% It acts as a convenience wrapper around synap_torch_nif and synap_onnx_nif.
%%% 
%%% Based on nifinity guide patterns for robust NIF integration.
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(synapnif).

-export([
    % Unified model management
    load_model/2,
    load_model_async/2,
    unload_model/1,
    create_model/1,
    get_model_info/1,
    predict/2,
    predict_async/2,
    
    % Tensor operations (PyTorch)
    create_tensor/2,
    create_tensor_async/2,
    create_zeros_tensor/1,
    tensor_shape/1,
    tensor_data/1,
    tensor_add/2,
    tensor_mul/2,
    tensor_div/2,
    tensor_sub/2,
    
    % ONNX tensor operations
    onnx_create_tensor/3,
    onnx_tensor_to_list/1,
    onnx_tensor_shape/1,
    torch_to_onnx_tensor/1,
    onnx_to_torch_tensor/1,
    
    % PyTorch training operations
    torch_train/5,
    torch_train_async/5,
    torch_save_checkpoint/2,
    torch_load_checkpoint/2,
    torch_load_checkpoint_from_binary/2,
    torch_create_tensor_from_list/2,
    torch_set_training_mode/2,
    
    % Reinforcement Learning
    dqn_forward/2,
    dqn_forward_async/2,
    epsilon_greedy_action/2,
    dqn_train_step/4,
    dqn_train_step_async/4,
    actor_critic_forward/2,
    actor_critic_forward_async/2,
    ppo_train_step/3,
    ppo_train_step_async/3,
    create_replay_buffer/1,
    add_experience/6,
    sample_batch/2,
    sample_batch_async/2,
    
    % Transformer operations
    multi_head_attention/4,
    multi_head_attention_async/4,
    add_positional_encoding/3,
    bert_forward/4,
    bert_forward_async/4,
    gpt_forward/2,
    gpt_forward_async/2,
    gpt_generate/5,
    gpt_generate_async/5,
    layer_norm/2,
    
    % Advanced tensor operations
    concat_tensors/2,
    expand_tensor/2,
    select_tensor/3,
    relu/1,
    sigmoid/1,
    tanh/1,
    softmax/1,
    
    % Neural network operations
    conv2d/4,
    batch_norm/5,
    linear/3,
    dropout/2,
    
    % Backend-specific access
    torch_nif/0,
    onnx_nif/0,
    
    % Testing and utilities
    test_all/0,
    get_backend_versions/0,
    get_torch_version/0
]).

%%%===================================================================
%%% API functions
%%%===================================================================

%%--------------------------------------------------------------------
%% @doc Load a model from file using specified backend
%% @spec load_model(Backend :: torch | onnx, ModelPath :: binary()) -> 
%%       {ok, ModelRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec load_model(torch | onnx, binary()) -> {ok, reference()} | {error, binary()}.
load_model(torch, ModelPath) ->
    synap_torch_nif:load_model(ModelPath);
load_model(onnx, ModelPath) ->
    synap_onnx_nif:load_model(ModelPath);
load_model(Backend, _ModelPath) ->
    {error, io_lib:format("Unknown backend: ~p", [Backend])}.

%%--------------------------------------------------------------------
%% @doc Create a new model for the specified backend
%% @spec create_model(Backend :: torch | onnx) -> 
%%       {ok, ModelRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec create_model(torch | onnx) -> {ok, reference()} | {error, binary()}.
create_model(torch) ->
    % For training, we need to create a model. For now, return an error
    % as model creation typically requires specific architecture definition
    {error, <<"Model creation not implemented - use load_model/2 with a model file">>};
create_model(onnx) ->
    {error, <<"ONNX model creation not supported">>};
create_model(Backend) ->
    {error, io_lib:format("Unknown backend: ~p", [Backend])}.

%%--------------------------------------------------------------------"Invalid backend: ", (atom_to_binary(Backend))/binary>>}.

%%--------------------------------------------------------------------
%% @doc Unload a model (backend agnostic)
%% @spec unload_model(ModelRef :: reference()) -> 
%%       ok | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec unload_model(reference()) -> ok | {error, binary()}.
unload_model(ModelRef) ->
    % Try both backends - one will succeed, other will fail gracefully
    case synap_torch_nif:unload_model(ModelRef) of
        ok -> ok;
        {error, _} ->
            synap_onnx_nif:unload_model(ModelRef)
    end.

%%--------------------------------------------------------------------
%% @doc Get model information (backend agnostic)  
%% @spec get_model_info(ModelRef :: reference()) -> 
%%       {ok, #{}} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec get_model_info(reference()) -> {ok, map()} | {error, binary()}.
get_model_info(ModelRef) ->
    % Try both backends
    case synap_torch_nif:get_model_info(ModelRef) of
        {ok, Info} -> {ok, Info};
        {error, _} ->
            synap_onnx_nif:get_model_info(ModelRef)
    end.

%%--------------------------------------------------------------------
%% @doc Make prediction with model and input data (backend agnostic)
%% @spec predict(ModelRef :: reference(), InputData :: list()) -> 
%%       {ok, OutputData :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec predict(reference(), list()) -> {ok, list()} | {error, binary()}.
predict(ModelRef, InputData) ->
    % Try both backends
    case synap_torch_nif:predict(ModelRef, InputData) of
        {ok, Output} -> {ok, Output};
        {error, _} ->
            synap_onnx_nif:predict(ModelRef, InputData)
    end.

%%--------------------------------------------------------------------
%% @doc Create a tensor (PyTorch backend)
%% @spec create_tensor(Data :: list(), Shape :: list()) -> 
%%       {ok, TensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec create_tensor(list(), list()) -> {ok, reference()} | {error, binary()}.
create_tensor(Data, Shape) ->
    synap_torch_nif:create_tensor(Data, Shape).

%%--------------------------------------------------------------------
%% @doc Create a tensor filled with zeros
%% @spec create_zeros_tensor(Shape :: list()) -> 
%%       {ok, TensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec create_zeros_tensor(list()) -> {ok, reference()} | {error, binary()}.
create_zeros_tensor(Shape) ->
    % Calculate total size and create zeros data
    Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
    ZerosData = lists:duplicate(Size, 0.0),
    synap_torch_nif:create_tensor(ZerosData, Shape, float32).

%%--------------------------------------------------------------------
%% @doc Get tensor shape (PyTorch backend)
%% @spec tensor_shape(TensorRef :: reference()) -> 
%%       {ok, Shape :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec tensor_shape(reference()) -> {ok, list()} | {error, binary()}.
tensor_shape(TensorRef) ->
    synap_torch_nif:tensor_shape(TensorRef).

%%--------------------------------------------------------------------
%% @doc Get tensor data (PyTorch backend)
%% @spec tensor_data(TensorRef :: reference()) -> 
%%       {ok, Data :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec tensor_data(reference()) -> {ok, list()} | {error, binary()}.
tensor_data(TensorRef) ->
    synap_torch_nif:tensor_to_list(TensorRef).

%%--------------------------------------------------------------------
%% @doc Create ONNX tensor from data and shape
%% @spec onnx_create_tensor(Data :: list(), Shape :: list(), DataType :: atom()) -> 
%%       {ok, TensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec onnx_create_tensor(list(), list(), atom()) -> {ok, reference()} | {error, binary()}.
onnx_create_tensor(Data, Shape, DataType) ->
    synap_onnx_nif:create_tensor(Data, Shape, DataType).

%%--------------------------------------------------------------------
%% @doc Convert ONNX tensor to list
%% @spec onnx_tensor_to_list(TensorRef :: reference()) -> 
%%       {ok, Data :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec onnx_tensor_to_list(reference()) -> {ok, list()} | {error, binary()}.
onnx_tensor_to_list(TensorRef) ->
    synap_onnx_nif:tensor_to_list(TensorRef).

%%--------------------------------------------------------------------
%% @doc Get ONNX tensor shape
%% @spec onnx_tensor_shape(TensorRef :: reference()) -> 
%%       {ok, Shape :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec onnx_tensor_shape(reference()) -> {ok, list()} | {error, binary()}.
onnx_tensor_shape(TensorRef) ->
    synap_onnx_nif:tensor_shape(TensorRef).

%%--------------------------------------------------------------------
%% @doc Convert PyTorch tensor to ONNX tensor
%% @spec torch_to_onnx_tensor(TorchTensorRef :: reference()) -> 
%%       {ok, ONNXTensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec torch_to_onnx_tensor(reference()) -> {ok, reference()} | {error, binary()}.
torch_to_onnx_tensor(TorchTensorRef) ->
    case synap_torch_nif:tensor_to_list(TorchTensorRef) of
        {ok, Data} ->
            case synap_torch_nif:tensor_shape(TorchTensorRef) of
                {ok, Shape} ->
                    synap_onnx_nif:create_tensor(Data, Shape, float32);
                {error, Reason} ->
                    {error, Reason}
            end;
        {error, Reason} ->
            {error, Reason}
    end.

%%--------------------------------------------------------------------
%% @doc Convert ONNX tensor to PyTorch tensor
%% @spec onnx_to_torch_tensor(ONNXTensorRef :: reference()) -> 
%%       {ok, TorchTensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec onnx_to_torch_tensor(reference()) -> {ok, reference()} | {error, binary()}.
onnx_to_torch_tensor(ONNXTensorRef) ->
    case synap_onnx_nif:tensor_to_list(ONNXTensorRef) of
        {ok, Data} ->
            case synap_onnx_nif:tensor_shape(ONNXTensorRef) of
                {ok, Shape} ->
                    synap_torch_nif:create_tensor(Data, Shape, float32);
                {error, Reason} ->
                    {error, Reason}
            end;
        {error, Reason} ->
            {error, Reason}
    end.

%%--------------------------------------------------------------------
%% @doc Get reference to PyTorch NIF module
%%--------------------------------------------------------------------
-spec torch_nif() -> module().
torch_nif() ->
    synap_torch_nif.

%%--------------------------------------------------------------------
%% @doc Get reference to ONNX NIF module
%%--------------------------------------------------------------------
-spec onnx_nif() -> module().
onnx_nif() ->
    synap_onnx_nif.

%%--------------------------------------------------------------------
%% @doc Test all NIF functionality
%%--------------------------------------------------------------------
-spec test_all() -> ok.
test_all() ->
    io:format("Testing SynapNIF unified interface...~n"),
    
    % Test PyTorch NIF
    io:format("Testing PyTorch NIF:~n"),
    case synap_torch_nif:test_torch() of
        {ok, TorchMsg} ->
            io:format("  ✓ PyTorch: ~s~n", [TorchMsg]);
        {error, TorchError} ->
            io:format("  ✗ PyTorch: ~s~n", [TorchError])
    end,
    
    % Test ONNX NIF
    io:format("Testing ONNX NIF:~n"),
    case synap_onnx_nif:test_onnx() of
        {ok, OnnxMsg} ->
            io:format("  ✓ ONNX: ~s~n", [OnnxMsg]);
        {error, OnnxError} ->
            io:format("  ✗ ONNX: ~s~n", [OnnxError])
    end,
    
    io:format("SynapNIF test completed!~n"),
    ok.

%%--------------------------------------------------------------------
%% @doc Get versions of all backends
%%--------------------------------------------------------------------
-spec get_backend_versions() -> map().
get_backend_versions() ->
    TorchVersion = case synap_torch_nif:get_torch_version() of
        {ok, TorchVer} -> TorchVer;
        {error, TorchErr} -> TorchErr
    end,
    
    OnnxVersion = case synap_onnx_nif:get_onnx_version() of
        {ok, OnnxVer} -> OnnxVer;
        {error, OnnxErr} -> OnnxErr
    end,
    
    #{
        torch => TorchVersion,
        onnx => OnnxVersion
    }.

%%--------------------------------------------------------------------
%% @doc Get PyTorch version
%%--------------------------------------------------------------------
-spec get_torch_version() -> {ok, binary()} | {error, binary()}.
get_torch_version() ->
    synap_torch_nif:get_torch_version().

%%--------------------------------------------------------------------
%% @doc Train PyTorch model
%%--------------------------------------------------------------------
-spec torch_train(reference(), term(), term(), float(), non_neg_integer()) -> 
    {ok, float()} | {error, string()}.
torch_train(ModelRef, Inputs, Targets, LearningRate, Epochs) ->
    synap_torch_nif:train(ModelRef, Inputs, Targets, LearningRate, Epochs).

%%--------------------------------------------------------------------
%% @doc Set training mode for PyTorch model
%%--------------------------------------------------------------------
-spec torch_set_training_mode(reference(), boolean()) -> ok | {error, string()}.
torch_set_training_mode(ModelRef, Training) ->
    synap_torch_nif:set_training_mode(ModelRef, Training).

%%--------------------------------------------------------------------
%% @doc Save PyTorch model checkpoint to file
%%--------------------------------------------------------------------
-spec torch_save_checkpoint(reference(), string()) -> ok | {error, string()}.
torch_save_checkpoint(ModelRef, FilePath) ->
    synap_torch_nif:save_checkpoint(ModelRef, FilePath).

%%--------------------------------------------------------------------
%% @doc Load PyTorch model checkpoint from file
%%--------------------------------------------------------------------
-spec torch_load_checkpoint(reference(), string()) -> ok | {error, string()}.
torch_load_checkpoint(ModelRef, FilePath) ->
    synap_torch_nif:load_checkpoint(ModelRef, FilePath).

%%--------------------------------------------------------------------
%% @doc Load PyTorch model checkpoint from binary
%%--------------------------------------------------------------------
-spec torch_load_checkpoint_from_binary(reference(), binary()) -> ok | {error, string()}.
torch_load_checkpoint_from_binary(ModelRef, CheckpointBinary) ->
    synap_torch_nif:load_checkpoint_from_binary(ModelRef, CheckpointBinary).

%%--------------------------------------------------------------------
%% @doc Create PyTorch tensor from list
%%--------------------------------------------------------------------
-spec torch_create_tensor_from_list(list(), list()) -> {ok, reference()} | {error, string()}.
torch_create_tensor_from_list(Data, Shape) ->
    synap_torch_nif:create_tensor_from_list(Data, Shape).

%%%===================================================================
%%% Async Wrapper Functions (for dirty NIF operations)
%%%===================================================================

%%--------------------------------------------------------------------
%% @doc Load model asynchronously with result handling
%% @spec load_model_async(Backend :: torch | onnx, ModelPath :: binary()) -> 
%%       {ok, ModelRef} | {error, Reason}
%%--------------------------------------------------------------------
-spec load_model_async(torch | onnx, binary()) -> {ok, reference()} | {error, binary()}.
load_model_async(torch, ModelPath) ->
    case synap_torch_nif:load_model(ModelPath) of
        {ok, ModelRef} ->
            % Wait for async result
            receive
                {torch_nif, load_model_result, _Duration} ->
                    {ok, ModelRef};
                {torch_nif, load_model_error, Error} ->
                    {error, Error}
            after 30000 -> % 30 second timeout
                {error, <<"Model loading timeout">>}
            end;
        Error ->
            Error
    end;
load_model_async(onnx, ModelPath) ->
    % ONNX is not using async yet
    synap_onnx_nif:load_model(ModelPath);
load_model_async(Backend, _ModelPath) ->
    {error, io_lib:format("Unknown backend: ~p", [Backend])}.

%%--------------------------------------------------------------------
%% @doc Predict asynchronously with result handling
%% @spec predict_async(ModelRef :: reference(), InputTensor :: reference()) -> 
%%       {ok, OutputTensor, Duration} | {error, Reason}
%%--------------------------------------------------------------------
-spec predict_async(reference(), reference()) -> {ok, reference(), integer()} | {error, binary()}.
predict_async(ModelRef, InputTensor) ->
    case synap_torch_nif:predict(ModelRef, InputTensor) of
        ok ->
            % Wait for async result
            receive
                {torch_nif, predict_result, OutputTensor, Duration} ->
                    {ok, OutputTensor, Duration};
                {torch_nif, predict_error, Error} ->
                    {error, Error}
            after 30000 -> % 30 second timeout
                {error, <<"Prediction timeout">>}
            end;
        Error ->
            Error
    end.

%%--------------------------------------------------------------------
%% @doc Create tensor asynchronously with result handling
%% @spec create_tensor_async(Data :: list(), Shape :: list()) -> 
%%       {ok, TensorRef, Duration} | {error, Reason}
%%--------------------------------------------------------------------
-spec create_tensor_async(list(), list()) -> {ok, reference(), integer()} | {error, binary()}.
create_tensor_async(Data, Shape) ->
    case synap_torch_nif:create_tensor_from_list(Data, Shape) of
        {ok, TensorRef} ->
            % Wait for async result
            receive
                {torch_nif, create_tensor_result, Duration} ->
                    {ok, TensorRef, Duration};
                {torch_nif, create_tensor_error, Error} ->
                    {error, Error}
            after 30000 -> % 30 second timeout
                {error, <<"Tensor creation timeout">>}
            end;
        Error ->
            Error
    end.

%%--------------------------------------------------------------------
%% @doc Train model asynchronously with result handling
%% @spec torch_train_async(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) -> 
%%       {ok, FinalLoss, Duration} | {error, Reason}
%%--------------------------------------------------------------------
-spec torch_train_async(reference(), reference(), reference(), float(), integer()) -> 
    {ok, float(), integer()} | {error, binary()}.
torch_train_async(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) ->
    case synap_torch_nif:train(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) of
        ok ->
            % Wait for async result
            receive
                {torch_nif, train_result, FinalLoss, Duration} ->
                    {ok, FinalLoss, Duration};
                {torch_nif, train_error, Error} ->
                    {error, Error}
            after 120000 -> % 2 minute timeout for training
                {error, <<"Training timeout">>}
            end;
        Error ->
            Error
    end.

%%--------------------------------------------------------------------
%% @doc Tensor operations - direct passthrough to PyTorch
%%--------------------------------------------------------------------
-spec tensor_add(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_add(TensorA, TensorB) ->
    synap_torch_nif:tensor_add(TensorA, TensorB).

-spec tensor_mul(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_mul(TensorA, TensorB) ->
    synap_torch_nif:tensor_mul(TensorA, TensorB).

-spec tensor_div(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_div(TensorA, TensorB) ->
    synap_torch_nif:tensor_div(TensorA, TensorB).

-spec tensor_sub(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_sub(TensorA, TensorB) ->
    synap_torch_nif:tensor_sub(TensorA, TensorB).

%%--------------------------------------------------------------------
%% @doc Activation functions - direct passthrough to PyTorch
%%--------------------------------------------------------------------
-spec relu(reference()) -> {ok, reference()} | {error, binary()}.
relu(Tensor) ->
    synap_torch_nif:relu(Tensor).

-spec sigmoid(reference()) -> {ok, reference()} | {error, binary()}.
sigmoid(Tensor) ->
    synap_torch_nif:sigmoid(Tensor).

-spec tanh(reference()) -> {ok, reference()} | {error, binary()}.
tanh(Tensor) ->
    synap_torch_nif:tanh(Tensor).

-spec softmax(reference()) -> {ok, reference()} | {error, binary()}.
softmax(Tensor) ->
    synap_torch_nif:softmax(Tensor).

%%--------------------------------------------------------------------
%% @doc Neural network operations - direct passthrough to PyTorch
%%--------------------------------------------------------------------
-spec conv2d(reference(), reference(), list(), list()) -> {ok, reference()} | {error, binary()}.
conv2d(Input, Weight, Stride, Padding) ->
    synap_torch_nif:conv2d(Input, Weight, Stride, Padding).

-spec batch_norm(reference(), reference(), reference(), reference(), boolean()) -> {ok, reference()} | {error, binary()}.
batch_norm(Input, RunningMean, RunningVar, Weight, Training) ->
    synap_torch_nif:batch_norm(Input, RunningMean, RunningVar, Weight, Training).

-spec linear(reference(), reference(), reference()) -> {ok, reference()} | {error, binary()}.
linear(Input, Weight, Bias) ->
    synap_torch_nif:linear(Input, Weight, Bias).

-spec dropout(reference(), float()) -> {ok, reference()} | {error, binary()}.
dropout(Input, DropoutRate) ->
    synap_torch_nif:dropout(Input, DropoutRate).

%%--------------------------------------------------------------------
%% @doc Reinforcement Learning operations
%%--------------------------------------------------------------------
-spec dqn_forward(reference(), reference()) -> {ok, reference()} | {error, binary()}.
dqn_forward(ModelRef, StateTensor) ->
    synap_torch_nif:dqn_forward(ModelRef, StateTensor).

-spec dqn_forward_async(reference(), reference()) -> {ok, reference(), integer()} | {error, binary()}.
dqn_forward_async(ModelRef, StateTensor) ->
    case synap_torch_nif:dqn_forward(ModelRef, StateTensor) of
        {ok, Result} ->
            {ok, Result, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec epsilon_greedy_action(reference(), float()) -> {ok, integer()} | {error, binary()}.
epsilon_greedy_action(QValues, Epsilon) ->
    synap_torch_nif:epsilon_greedy_action(QValues, Epsilon).

-spec dqn_train_step(reference(), list(), float(), reference()) -> ok | {error, binary()}.
dqn_train_step(ModelRef, Experience, Gamma, TargetModel) ->
    synap_torch_nif:dqn_train_step(ModelRef, Experience, Gamma, TargetModel).

-spec dqn_train_step_async(reference(), list(), float(), reference()) -> {ok, integer()} | {error, binary()}.
dqn_train_step_async(ModelRef, Experience, Gamma, TargetModel) ->
    case synap_torch_nif:dqn_train_step(ModelRef, Experience, Gamma, TargetModel) of
        ok ->
            {ok, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec actor_critic_forward(reference(), reference()) -> {ok, {reference(), reference()}} | {error, binary()}.
actor_critic_forward(ModelRef, StateTensor) ->
    synap_torch_nif:actor_critic_forward(ModelRef, StateTensor).

-spec actor_critic_forward_async(reference(), reference()) -> {ok, {reference(), reference()}, integer()} | {error, binary()}.
actor_critic_forward_async(ModelRef, StateTensor) ->
    case synap_torch_nif:actor_critic_forward(ModelRef, StateTensor) of
        {ok, Result} ->
            {ok, Result, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec ppo_train_step(reference(), list(), float()) -> ok | {error, binary()}.
ppo_train_step(ModelRef, Trajectories, ClipRatio) ->
    synap_torch_nif:ppo_train_step(ModelRef, Trajectories, ClipRatio).

-spec ppo_train_step_async(reference(), list(), float()) -> {ok, integer()} | {error, binary()}.
ppo_train_step_async(ModelRef, Trajectories, ClipRatio) ->
    case synap_torch_nif:ppo_train_step(ModelRef, Trajectories, ClipRatio) of
        ok ->
            {ok, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec create_replay_buffer(integer()) -> {ok, reference()} | {error, binary()}.
create_replay_buffer(Capacity) ->
    synap_torch_nif:create_replay_buffer(Capacity).

-spec add_experience(reference(), reference(), integer(), float(), reference(), boolean()) -> ok | {error, binary()}.
add_experience(ReplayBuffer, State, Action, Reward, NextState, Done) ->
    synap_torch_nif:add_experience(ReplayBuffer, State, Action, Reward, NextState, Done).

-spec sample_batch(reference(), integer()) -> {ok, list()} | {error, binary()}.
sample_batch(ReplayBuffer, BatchSize) ->
    synap_torch_nif:sample_batch(ReplayBuffer, BatchSize).

-spec sample_batch_async(reference(), integer()) -> {ok, list(), integer()} | {error, binary()}.
sample_batch_async(ReplayBuffer, BatchSize) ->
    case synap_torch_nif:sample_batch(ReplayBuffer, BatchSize) of
        {ok, Result} ->
            {ok, Result, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

%%--------------------------------------------------------------------
%% @doc Transformer operations
%%--------------------------------------------------------------------
-spec multi_head_attention(reference(), reference(), reference(), integer()) -> {ok, reference()} | {error, binary()}.
multi_head_attention(Query, Key, Value, NumHeads) ->
    synap_torch_nif:multi_head_attention(Query, Key, Value, NumHeads).

-spec multi_head_attention_async(reference(), reference(), reference(), integer()) -> {ok, reference(), integer()} | {error, binary()}.
multi_head_attention_async(Query, Key, Value, NumHeads) ->
    case synap_torch_nif:multi_head_attention(Query, Key, Value, NumHeads) of
        {ok, Result} ->
            {ok, Result, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec add_positional_encoding(reference(), integer(), integer()) -> {ok, reference()} | {error, binary()}.
add_positional_encoding(InputTensor, MaxSeqLen, ModelDim) ->
    synap_torch_nif:add_positional_encoding(InputTensor, MaxSeqLen, ModelDim).

-spec bert_forward(reference(), reference(), reference(), reference()) -> {ok, {reference(), reference()}} | {error, binary()}.
bert_forward(ModelRef, InputIds, AttentionMask, TokenTypeIds) ->
    synap_torch_nif:bert_forward(ModelRef, InputIds, AttentionMask, TokenTypeIds).

-spec bert_forward_async(reference(), reference(), reference(), reference()) -> {ok, {reference(), reference()}, integer()} | {error, binary()}.
bert_forward_async(ModelRef, InputIds, AttentionMask, TokenTypeIds) ->
    case synap_torch_nif:bert_forward(ModelRef, InputIds, AttentionMask, TokenTypeIds) of
        {ok, Result} ->
            {ok, Result, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec gpt_forward(reference(), reference()) -> {ok, reference()} | {error, binary()}.
gpt_forward(ModelRef, InputIds) ->
    synap_torch_nif:gpt_forward(ModelRef, InputIds).

-spec gpt_forward_async(reference(), reference()) -> {ok, reference(), integer()} | {error, binary()}.
gpt_forward_async(ModelRef, InputIds) ->
    case synap_torch_nif:gpt_forward(ModelRef, InputIds) of
        {ok, Result} ->
            {ok, Result, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec gpt_generate(reference(), reference(), integer(), float(), integer()) -> {ok, reference()} | {error, binary()}.
gpt_generate(ModelRef, InputIds, MaxLength, Temperature, TopK) ->
    synap_torch_nif:gpt_generate(ModelRef, InputIds, MaxLength, Temperature, TopK).

-spec gpt_generate_async(reference(), reference(), integer(), float(), integer()) -> {ok, reference(), integer()} | {error, binary()}.
gpt_generate_async(ModelRef, InputIds, MaxLength, Temperature, TopK) ->
    case synap_torch_nif:gpt_generate(ModelRef, InputIds, MaxLength, Temperature, TopK) of
        {ok, Result} ->
            {ok, Result, 0};  % No async timing for sync operations
        Error ->
            Error
    end.

-spec layer_norm(reference(), reference()) -> {ok, reference()} | {error, binary()}.
layer_norm(Input, NormParams) ->
    synap_torch_nif:layer_norm(Input, NormParams).

%%--------------------------------------------------------------------
%% @doc Advanced tensor operations
%%--------------------------------------------------------------------
-spec concat_tensors(list(), integer()) -> {ok, reference()} | {error, binary()}.
concat_tensors(Tensors, Dim) ->
    synap_torch_nif:concat_tensors(Tensors, Dim).

-spec expand_tensor(reference(), list()) -> {ok, reference()} | {error, binary()}.
expand_tensor(Tensor, NewShape) ->
    synap_torch_nif:expand_tensor(Tensor, NewShape).

-spec select_tensor(reference(), integer(), integer()) -> {ok, reference()} | {error, binary()}.
select_tensor(Tensor, Dim, Index) ->
    synap_torch_nif:select_tensor(Tensor, Dim, Index).
