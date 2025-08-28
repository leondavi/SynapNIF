%%%-------------------------------------------------------------------
%%% @doc
%%% SynapNIF PyTorch NIF Module
%%% 
%%% This module provides Erlang NIF bindings for PyTorch operations.
%%% Based on nifinity guide patterns that actually work.
%%% 
%%% Key patterns:
%%% - All exports must match C++ function table exactly
%%% - Proper error handling and validation
%%% - Safe memory management
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(synap_torch_nif).

%% API exports - CRITICAL: Must match C++ function table exactly
-export([
    % Model management
    load_model/1,
    unload_model/1,
    get_model_info/1,
    
    % Tensor operations
    create_tensor/2,
    create_tensor/3,
    create_tensor_from_list/2,
    tensor_shape/1,
    tensor_data/1,
    tensor_to_list/1,
    reshape/2,
    matmul/2,
    add/2,
    softmax/2,
    tensor_add/2,
    tensor_mul/2,
    tensor_div/2,
    tensor_sub/2,
    tensor_div_scalar/2,
    
    % Activation functions
    relu/1,
    sigmoid/1,
    tanh/1,
    softmax/1,
    
    % Neural network operations
    conv2d/4,
    batch_norm/5,
    linear/3,
    dropout/2,
    
    % Inference
    forward/2,
    predict/2,
    
    % Training
    train/5,
    set_training_mode/2,
    save_checkpoint/2,
    load_checkpoint/2,
    load_checkpoint_from_binary/2,
    
    % Reinforcement Learning
    dqn_forward/2,
    epsilon_greedy_action/2,
    dqn_train_step/4,
    actor_critic_forward/2,
    ppo_train_step/3,
    create_replay_buffer/1,
    add_experience/6,
    sample_batch/2,
    
    % Transformer operations
    multi_head_attention/4,
    add_positional_encoding/3,
    bert_forward/4,
    gpt_forward/2,
    gpt_generate/5,
    layer_norm/2,
    concat_tensors/2,
    expand_tensor/2,
    select_tensor/3,
    
    % Utilities
    test_torch/0,
    get_torch_version/0
]).

%% Internal NIF functions - must match C++ function table exactly
-export([
    load_model_nif/1
]).

%% NIF loading
-on_load(init/0).

%%%===================================================================
%%% API functions
%%%===================================================================

%%--------------------------------------------------------------------
%% @doc Load a PyTorch model from file path
%% @spec load_model(ModelPath :: binary() | string()) -> 
%%       {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec load_model(binary() | string()) -> {ok, reference()} | {error, binary()}.
load_model(ModelPath) when is_list(ModelPath) ->
    % Convert string to binary
    load_model(list_to_binary(ModelPath));
load_model(ModelPath) when is_binary(ModelPath) ->
    % Call the NIF with binary path
    load_model_nif(ModelPath);
load_model(_) ->
    {error, <<"Model path must be a string or binary">>}.

%% Internal NIF function - matches C++ function table
load_model_nif(_ModelPath) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Unload a PyTorch model
%% @spec unload_model(ModelRef :: reference()) -> 
%%       ok | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec unload_model(reference()) -> ok | {error, binary()}.
unload_model(_ModelRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get information about a loaded model
%% @spec get_model_info(ModelRef :: reference()) -> 
%%       {ok, #{}} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec get_model_info(reference()) -> {ok, map()} | {error, binary()}.
get_model_info(_ModelRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Create a tensor from data and shape
%% @spec create_tensor(Data :: list(), Shape :: list()) -> 
%%       {ok, TensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec create_tensor(list(), list()) -> {ok, reference()} | {error, binary()}.
create_tensor(_Data, _Shape) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Create a tensor from a list of data with specified shape
%% @spec create_tensor_from_list(Data :: list(), Shape :: list()) -> 
%%       {ok, TensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec create_tensor_from_list(list(), list()) -> {ok, reference()} | {error, binary()}.
create_tensor_from_list(_Data, _Shape) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get tensor shape
%% @spec tensor_shape(TensorRef :: reference()) -> 
%%       {ok, Shape :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec tensor_shape(reference()) -> {ok, list()} | {error, binary()}.
tensor_shape(_TensorRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get tensor data as list
%% @spec tensor_data(TensorRef :: reference()) -> 
%%       {ok, Data :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec tensor_data(reference()) -> {ok, list()} | {error, binary()}.
tensor_data(_TensorRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Create a tensor from data, shape, and dtype
%% @spec create_tensor(Data :: list(), Shape :: list(), DType :: atom()) -> 
%%       {ok, TensorRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec create_tensor(list(), list(), atom()) -> {ok, reference()} | {error, binary()}.
create_tensor(_Data, _Shape, _DType) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Convert tensor to list
%% @spec tensor_to_list(TensorRef :: reference()) -> 
%%       {ok, Data :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec tensor_to_list(reference()) -> {ok, list()} | {error, binary()}.
tensor_to_list(_TensorRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Reshape tensor to new shape
%% @spec reshape(TensorRef :: reference(), NewShape :: list()) -> 
%%       {ok, ReshapedTensor :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec reshape(reference(), list()) -> {ok, reference()} | {error, binary()}.
reshape(_TensorRef, _NewShape) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Matrix multiplication of two tensors
%% @spec matmul(TensorA :: reference(), TensorB :: reference()) -> 
%%       {ok, ResultTensor :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec matmul(reference(), reference()) -> {ok, reference()} | {error, binary()}.
matmul(_TensorA, _TensorB) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Add two tensors
%% @spec add(TensorA :: reference(), TensorB :: reference()) -> 
%%       {ok, ResultTensor :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec add(reference(), reference()) -> {ok, reference()} | {error, binary()}.
add(_TensorA, _TensorB) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Apply softmax to tensor along specified dimension
%% @spec softmax(TensorRef :: reference(), Dim :: integer()) -> 
%%       {ok, ResultTensor :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec softmax(reference(), integer()) -> {ok, reference()} | {error, binary()}.
softmax(_TensorRef, _Dim) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Run forward pass on model with input tensor
%% @spec forward(ModelRef :: reference(), TensorRef :: reference()) -> 
%%       {ok, OutputTensor :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec forward(reference(), reference()) -> {ok, reference()} | {error, binary()}.
forward(_ModelRef, _TensorRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Make prediction with model and input data
%% @spec predict(ModelRef :: reference(), InputData :: list()) -> 
%%       {ok, OutputData :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec predict(reference(), list()) -> {ok, list()} | {error, binary()}.
predict(_ModelRef, _InputData) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Test PyTorch functionality
%% @spec test_torch() -> {ok, binary()} | {error, binary()}
%%--------------------------------------------------------------------
-spec test_torch() -> {ok, binary()} | {error, binary()}.
test_torch() ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get PyTorch version
%% @spec get_torch_version() -> {ok, binary()} | {error, binary()}
%%--------------------------------------------------------------------
-spec get_torch_version() -> {ok, binary()} | {error, binary()}.
get_torch_version() ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Train a model with training data and targets
%% @spec train(ModelRef :: reference(), Inputs :: term(), 
%%             Targets :: term(), LearningRate :: float(), 
%%             Epochs :: non_neg_integer()) -> {ok, float()} | {error, binary()}
%%--------------------------------------------------------------------
-spec train(reference(), term(), term(), float(), non_neg_integer()) -> {ok, float()} | {error, binary()}.
train(_ModelRef, _Inputs, _Targets, _LearningRate, _Epochs) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Set training mode for the model
%% @spec set_training_mode(ModelRef :: reference(), IsTraining :: boolean()) -> 
%%       ok | {error, binary()}
%%--------------------------------------------------------------------
-spec set_training_mode(reference(), boolean()) -> ok | {error, binary()}.
set_training_mode(_ModelRef, _IsTraining) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Save model checkpoint to file
%% @spec save_checkpoint(ModelRef :: reference(), CheckpointPath :: string()) -> 
%%       ok | {error, binary()}
%%--------------------------------------------------------------------
-spec save_checkpoint(reference(), string()) -> ok | {error, binary()}.
save_checkpoint(_ModelRef, _CheckpointPath) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Load model checkpoint from file
%% @spec load_checkpoint(ModelRef :: reference(), CheckpointPath :: string()) -> 
%%       ok | {error, binary()}
%%--------------------------------------------------------------------
-spec load_checkpoint(reference(), string()) -> ok | {error, binary()}.
load_checkpoint(_ModelRef, _CheckpointPath) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Load model checkpoint from binary data
%% @spec load_checkpoint_from_binary(ModelRef :: reference(), CheckpointData :: binary()) -> 
%%       ok | {error, binary()}
%%--------------------------------------------------------------------
-spec load_checkpoint_from_binary(reference(), binary()) -> ok | {error, binary()}.
load_checkpoint_from_binary(_ModelRef, _CheckpointData) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Add two tensors element-wise
%% @spec tensor_add(reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tensor_add(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_add(_TensorA, _TensorB) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Multiply two tensors element-wise
%% @spec tensor_mul(reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tensor_mul(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_mul(_TensorA, _TensorB) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Divide two tensors element-wise
%% @spec tensor_div(reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tensor_div(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_div(_TensorA, _TensorB) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Subtract two tensors element-wise
%% @spec tensor_sub(reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tensor_sub(reference(), reference()) -> {ok, reference()} | {error, binary()}.
tensor_sub(_TensorA, _TensorB) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Divide tensor by scalar
%% @spec tensor_div_scalar(reference(), float()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tensor_div_scalar(reference(), float()) -> {ok, reference()} | {error, binary()}.
tensor_div_scalar(_Tensor, _Scalar) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Apply ReLU activation function
%% @spec relu(reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec relu(reference()) -> {ok, reference()} | {error, binary()}.
relu(_Tensor) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Apply Sigmoid activation function
%% @spec sigmoid(reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec sigmoid(reference()) -> {ok, reference()} | {error, binary()}.
sigmoid(_Tensor) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Apply Tanh activation function
%% @spec tanh(reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tanh(reference()) -> {ok, reference()} | {error, binary()}.
tanh(_Tensor) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Apply Softmax activation function
%% @spec softmax(reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec softmax(reference()) -> {ok, reference()} | {error, binary()}.
softmax(_Tensor) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc 2D Convolution operation
%% @spec conv2d(reference(), reference(), list(), list()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec conv2d(reference(), reference(), list(), list()) -> {ok, reference()} | {error, binary()}.
conv2d(_Input, _Weight, _Stride, _Padding) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Batch normalization
%% @spec batch_norm(reference(), reference(), reference(), reference(), boolean()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec batch_norm(reference(), reference(), reference(), reference(), boolean()) -> {ok, reference()} | {error, binary()}.
batch_norm(_Input, _RunningMean, _RunningVar, _Weight, _Training) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Linear transformation
%% @spec linear(reference(), reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec linear(reference(), reference(), reference()) -> {ok, reference()} | {error, binary()}.
linear(_Input, _Weight, _Bias) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Dropout regularization
%% @spec dropout(reference(), float()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec dropout(reference(), float()) -> {ok, reference()} | {error, binary()}.
dropout(_Input, _DropoutRate) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc DQN forward pass
%% @spec dqn_forward(reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec dqn_forward(reference(), reference()) -> {ok, reference()} | {error, binary()}.
dqn_forward(_ModelRef, _StateTensor) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Epsilon-greedy action selection
%% @spec epsilon_greedy_action(reference(), float()) -> {ok, integer()} | {error, binary()}
%%--------------------------------------------------------------------
-spec epsilon_greedy_action(reference(), float()) -> {ok, integer()} | {error, binary()}.
epsilon_greedy_action(_QValues, _Epsilon) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc DQN training step
%% @spec dqn_train_step(reference(), list(), float(), reference()) -> ok | {error, binary()}
%%--------------------------------------------------------------------
-spec dqn_train_step(reference(), list(), float(), reference()) -> ok | {error, binary()}.
dqn_train_step(_ModelRef, _Experience, _Gamma, _TargetModel) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Actor-critic forward pass
%% @spec actor_critic_forward(reference(), reference()) -> {ok, {reference(), reference()}} | {error, binary()}
%%--------------------------------------------------------------------
-spec actor_critic_forward(reference(), reference()) -> {ok, {reference(), reference()}} | {error, binary()}.
actor_critic_forward(_ModelRef, _StateTensor) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc PPO training step
%% @spec ppo_train_step(reference(), list(), float()) -> ok | {error, binary()}
%%--------------------------------------------------------------------
-spec ppo_train_step(reference(), list(), float()) -> ok | {error, binary()}.
ppo_train_step(_ModelRef, _Trajectories, _ClipRatio) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Create replay buffer for experience replay
%% @spec create_replay_buffer(integer()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec create_replay_buffer(integer()) -> {ok, reference()} | {error, binary()}.
create_replay_buffer(_Capacity) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Add experience to replay buffer
%% @spec add_experience(reference(), reference(), integer(), float(), reference(), boolean()) -> ok | {error, binary()}
%%--------------------------------------------------------------------
-spec add_experience(reference(), reference(), integer(), float(), reference(), boolean()) -> ok | {error, binary()}.
add_experience(_ReplayBuffer, _State, _Action, _Reward, _NextState, _Done) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Sample batch from replay buffer
%% @spec sample_batch(reference(), integer()) -> {ok, list()} | {error, binary()}
%%--------------------------------------------------------------------
-spec sample_batch(reference(), integer()) -> {ok, list()} | {error, binary()}.
sample_batch(_ReplayBuffer, _BatchSize) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Multi-head attention mechanism
%% @spec multi_head_attention(reference(), reference(), reference(), integer()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec multi_head_attention(reference(), reference(), reference(), integer()) -> {ok, reference()} | {error, binary()}.
multi_head_attention(_Query, _Key, _Value, _NumHeads) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Add positional encoding to input embeddings
%% @spec add_positional_encoding(reference(), integer(), integer()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec add_positional_encoding(reference(), integer(), integer()) -> {ok, reference()} | {error, binary()}.
add_positional_encoding(_InputTensor, _MaxSeqLen, _ModelDim) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc BERT model forward pass
%% @spec bert_forward(reference(), reference(), reference(), reference()) -> {ok, {reference(), reference()}} | {error, binary()}
%%--------------------------------------------------------------------
-spec bert_forward(reference(), reference(), reference(), reference()) -> {ok, {reference(), reference()}} | {error, binary()}.
bert_forward(_ModelRef, _InputIds, _AttentionMask, _TokenTypeIds) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc GPT model forward pass
%% @spec gpt_forward(reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec gpt_forward(reference(), reference()) -> {ok, reference()} | {error, binary()}.
gpt_forward(_ModelRef, _InputIds) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc GPT text generation
%% @spec gpt_generate(reference(), reference(), integer(), float(), integer()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec gpt_generate(reference(), reference(), integer(), float(), integer()) -> {ok, reference()} | {error, binary()}.
gpt_generate(_ModelRef, _InputIds, _MaxLength, _Temperature, _TopK) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Layer normalization
%% @spec layer_norm(reference(), reference()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec layer_norm(reference(), reference()) -> {ok, reference()} | {error, binary()}.
layer_norm(_Input, _NormParams) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Concatenate tensors along specified dimension
%% @spec concat_tensors(list(), integer()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec concat_tensors(list(), integer()) -> {ok, reference()} | {error, binary()}.
concat_tensors(_Tensors, _Dim) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Expand tensor to new shape
%% @spec expand_tensor(reference(), list()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec expand_tensor(reference(), list()) -> {ok, reference()} | {error, binary()}.
expand_tensor(_Tensor, _NewShape) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Select elements from tensor along dimension
%% @spec select_tensor(reference(), integer(), integer()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec select_tensor(reference(), integer(), integer()) -> {ok, reference()} | {error, binary()}.
select_tensor(_Tensor, _Dim, _Index) ->
    erlang:nif_error("NIF library not loaded").

%%%===================================================================
%%% Internal functions
%%%===================================================================

%%--------------------------------------------------------------------
%% @doc Load the NIF library
%%--------------------------------------------------------------------
init() ->
    io:format("[DEBUG] synap_torch_nif init() called~n"),
    SoName = case code:priv_dir(synapnif) of
        {error, bad_name} ->
            io:format("[DEBUG] priv_dir failed, trying fallback~n"),
            case filelib:is_dir(filename:join(["..", priv])) of
                true ->
                    Path = filename:join(["..", priv, "synap_torch_nif"]),
                    io:format("[DEBUG] Using fallback path: ~p~n", [Path]),
                    Path;
                _ ->
                    Path = filename:join([priv, "synap_torch_nif"]),
                    io:format("[DEBUG] Using local path: ~p~n", [Path]),
                    Path
            end;
        Dir ->
            Path = filename:join(Dir, "synap_torch_nif"),
            io:format("[DEBUG] Using priv_dir path: ~p~n", [Path]),
            Path
    end,
    io:format("[DEBUG] Attempting to load NIF: ~p~n", [SoName]),
    Result = erlang:load_nif(SoName, 0),
    io:format("[DEBUG] NIF load result: ~p~n", [Result]),
    Result.
