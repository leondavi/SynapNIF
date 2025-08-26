-module(ml_train_statem).
-behaviour(gen_statem).

%% API
-export([
    start_link/1,
    start_link/2,
    stop/1,
    load_model/2,
    train/4,
    save_checkpoint/2,
    load_checkpoint/2,
    load_checkpoint_from_message/2,
    get_model_info/1,
    create_tensor/2,
    create_tensor_from_data/3,
    set_training_params/2,
    
    % Reinforcement Learning
    create_dqn_model/2,
    create_ppo_model/2,
    create_a3c_model/2,
    dqn_train_step/4,
    ppo_train_step/3,
    actor_critic_forward/2,
    create_replay_buffer/2,
    add_experience/7,
    sample_batch/3,
    
    % Transformer operations
    create_bert_model/2,
    create_gpt_model/2,
    create_transformer_model/2,
    bert_forward/5,
    gpt_forward/3,
    multi_head_attention/5,
    add_positional_encoding/4,
    
    % Advanced tensor operations
    tensor_add/3,
    tensor_mul/3,
    linear/4,
    conv2d/5,
    batch_norm/6,
    layer_norm/3
]).

%% gen_statem callbacks
-export([
    init/1,
    callback_mode/0,
    terminate/3,
    code_change/4
]).

%% State callbacks
-export([
    idle/3,
    loading/3,
    ready/3,
    training/3,
    saving_checkpoint/3
]).

-record(data, {
    backend :: torch | onnx,
    model_ref :: reference() | undefined,
    model_path :: string() | undefined,
    model_loaded = false :: boolean(),
    last_error :: string() | undefined,
    training_params :: map() | undefined,
    checkpoint_path :: string() | undefined,
    training_in_progress = false :: boolean(),
    model_type :: neural_net | dqn | ppo | a3c | bert | gpt | transformer | undefined,
    replay_buffer :: reference() | undefined,
    optimizer_params :: map() | undefined
}).

-type backend() :: torch | onnx.
-type ml_train_statem() :: pid().

%% API Functions

%% @doc Start the ML training state machine
-spec start_link(Backend :: backend()) -> {ok, ml_train_statem()} | {error, term()}.
start_link(Backend) ->
    gen_statem:start_link(?MODULE, [Backend], []).

%% @doc Start the ML training state machine with name
-spec start_link(Name :: atom(), Backend :: backend()) -> {ok, ml_train_statem()} | {error, term()}.
start_link(Name, Backend) ->
    gen_statem:start_link({local, Name}, ?MODULE, [Backend], []).

%% @doc Stop the state machine
-spec stop(StateMachine :: ml_train_statem()) -> ok.
stop(StateMachine) ->
    gen_statem:stop(StateMachine).

%% @doc Load a model from file
-spec load_model(StateMachine :: ml_train_statem(), ModelPath :: string()) -> 
    ok | {error, term()}.
load_model(StateMachine, ModelPath) ->
    gen_statem:call(StateMachine, {load_model, ModelPath}).

%% @doc Train the model
-spec train(StateMachine :: ml_train_statem(), TrainData :: [reference()], Labels :: [reference()], Epochs :: integer()) -> 
    ok | {error, term()}.
train(StateMachine, TrainData, Labels, Epochs) ->
    gen_statem:call(StateMachine, {train, TrainData, Labels, Epochs}, 60000). % 60 second timeout

%% @doc Save a checkpoint
-spec save_checkpoint(StateMachine :: ml_train_statem(), CheckpointPath :: string()) -> 
    ok | {error, term()}.
save_checkpoint(StateMachine, CheckpointPath) ->
    gen_statem:call(StateMachine, {save_checkpoint, CheckpointPath}).

%% @doc Load a checkpoint from file
-spec load_checkpoint(StateMachine :: ml_train_statem(), CheckpointPath :: string()) -> 
    ok | {error, term()}.
load_checkpoint(StateMachine, CheckpointPath) ->
    gen_statem:call(StateMachine, {load_checkpoint, CheckpointPath}).

%% @doc Load checkpoint from binary message
-spec load_checkpoint_from_message(StateMachine :: ml_train_statem(), CheckpointData :: binary()) -> 
    ok | {error, term()}.
load_checkpoint_from_message(StateMachine, CheckpointData) ->
    gen_statem:call(StateMachine, {load_checkpoint_from_message, CheckpointData}).

%% @doc Set training parameters
-spec set_training_params(StateMachine :: ml_train_statem(), Params :: map()) -> 
    ok | {error, term()}.
set_training_params(StateMachine, Params) ->
    gen_statem:call(StateMachine, {set_training_params, Params}).

%% @doc Get model information
-spec get_model_info(StateMachine :: ml_train_statem()) -> 
    #{backend => backend(), loaded => boolean(), path => string() | undefined, 
      training => boolean(), checkpoint_path => string() | undefined}.
get_model_info(StateMachine) ->
    gen_statem:call(StateMachine, get_model_info).

%% @doc Create a tensor with the model's backend
-spec create_tensor(StateMachine :: ml_train_statem(), Shape :: [integer()]) -> 
    {ok, reference()} | {error, term()}.
create_tensor(StateMachine, Shape) ->
    gen_statem:call(StateMachine, {create_tensor, Shape}).

%% @doc Create a tensor from data
-spec create_tensor_from_data(StateMachine :: ml_train_statem(), Data :: [number()], Shape :: [integer()]) -> 
    {ok, reference()} | {error, term()}.
create_tensor_from_data(StateMachine, Data, Shape) ->
    gen_statem:call(StateMachine, {create_tensor_from_data, Data, Shape}).

%% gen_statem callbacks

init([Backend]) ->
    case Backend of
        onnx ->
            {stop, {error, training_not_supported_for_onnx}};
        torch ->
            case synapnif:create_model(Backend) of
                {ok, ModelRef} ->
                    Data = #data{
                        backend = Backend,
                        model_ref = ModelRef
                    },
                    {ok, idle, Data};
                {error, Reason} ->
                    {stop, {failed_to_create_model, Reason}}
            end
    end.

callback_mode() ->
    state_functions.

%% State: idle
%% The model is created but not loaded yet
idle({call, From}, {load_model, ModelPath}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:load_model(ModelRef, ModelPath) of
        ok ->
            NewData = Data#data{
                model_path = ModelPath,
                model_loaded = true,
                last_error = undefined
            },
            {next_state, ready, NewData, [{reply, From, ok}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

idle({call, From}, {train, _TrainData, _Labels, _Epochs}, Data) ->
    {keep_state, Data, [{reply, From, {error, model_not_loaded}}]};

idle({call, From}, {load_checkpoint, CheckpointPath}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:torch_load_checkpoint(ModelRef, CheckpointPath) of
        ok ->
            NewData = Data#data{
                checkpoint_path = CheckpointPath,
                model_loaded = true,
                last_error = undefined
            },
            {next_state, ready, NewData, [{reply, From, ok}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

idle({call, From}, {load_checkpoint_from_message, CheckpointData}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:torch_load_checkpoint_from_binary(ModelRef, CheckpointData) of
        ok ->
            NewData = Data#data{
                model_loaded = true,
                last_error = undefined
            },
            {next_state, ready, NewData, [{reply, From, ok}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

idle({call, From}, {set_training_params, Params}, Data) ->
    NewData = Data#data{training_params = Params},
    {keep_state, NewData, [{reply, From, ok}]};

idle({call, From}, get_model_info, Data = #data{backend = Backend, model_loaded = Loaded, 
                                                model_path = Path, training_in_progress = Training,
                                                checkpoint_path = CheckpointPath}) ->
    Info = #{
        backend => Backend,
        loaded => Loaded,
        path => Path,
        training => Training,
        checkpoint_path => CheckpointPath
    },
    {keep_state, Data, [{reply, From, Info}]};

idle({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = synapnif:create_tensor(Backend, Shape),
    {keep_state, Data, [{reply, From, Result}]};

idle({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{}) ->
    Result = synapnif:torch_create_tensor_from_list(DataList, Shape),
    {keep_state, Data, [{reply, From, Result}]};

idle(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% State: loading
%% Currently loading a model (for future async loading support)
loading({call, From}, {load_model, _ModelPath}, Data) ->
    {keep_state, Data, [{reply, From, {error, already_loading}}]};

loading({call, From}, {train, _TrainData, _Labels, _Epochs}, Data) ->
    {keep_state, Data, [{reply, From, {error, model_loading}}]};

loading({call, From}, {set_training_params, Params}, Data) ->
    NewData = Data#data{training_params = Params},
    {keep_state, NewData, [{reply, From, ok}]};

loading({call, From}, get_model_info, Data = #data{backend = Backend, training_in_progress = Training}) ->
    Info = #{
        backend => Backend,
        loaded => false,
        path => undefined,
        training => Training,
        checkpoint_path => undefined
    },
    {keep_state, Data, [{reply, From, Info}]};

loading({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = synapnif:create_tensor(Backend, Shape),
    {keep_state, Data, [{reply, From, Result}]};

loading({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{}) ->
    Result = synapnif:torch_create_tensor_from_list(DataList, Shape),
    {keep_state, Data, [{reply, From, Result}]};

loading(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% State: ready
%% Model is loaded and ready for training
ready({call, From}, {load_model, ModelPath}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:load_model(ModelRef, ModelPath) of
        ok ->
            NewData = Data#data{
                model_path = ModelPath,
                last_error = undefined
            },
            {keep_state, NewData, [{reply, From, ok}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

ready({call, From}, {train, TrainData, Labels, Epochs}, Data = #data{model_ref = ModelRef, training_params = Params}) ->
    NewData = Data#data{training_in_progress = true},
    case synapnif:torch_train(ModelRef, TrainData, Labels, Epochs, Params) of
        ok ->
            FinalData = NewData#data{training_in_progress = false},
            {keep_state, FinalData, [{reply, From, ok}]};
        {error, Reason} ->
            FinalData = NewData#data{training_in_progress = false, last_error = Reason},
            {keep_state, FinalData, [{reply, From, {error, Reason}}]}
    end;

ready({call, From}, {save_checkpoint, CheckpointPath}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:torch_save_checkpoint(ModelRef, CheckpointPath) of
        ok ->
            NewData = Data#data{checkpoint_path = CheckpointPath},
            {keep_state, NewData, [{reply, From, ok}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

ready({call, From}, {load_checkpoint, CheckpointPath}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:torch_load_checkpoint(ModelRef, CheckpointPath) of
        ok ->
            NewData = Data#data{
                checkpoint_path = CheckpointPath,
                last_error = undefined
            },
            {keep_state, NewData, [{reply, From, ok}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

ready({call, From}, {load_checkpoint_from_message, CheckpointData}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:torch_load_checkpoint_from_binary(ModelRef, CheckpointData) of
        ok ->
            NewData = Data#data{last_error = undefined},
            {keep_state, NewData, [{reply, From, ok}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

ready({call, From}, {set_training_params, Params}, Data) ->
    NewData = Data#data{training_params = Params},
    {keep_state, NewData, [{reply, From, ok}]};

ready({call, From}, get_model_info, Data = #data{backend = Backend, model_loaded = Loaded, 
                                                 model_path = Path, training_in_progress = Training,
                                                 checkpoint_path = CheckpointPath}) ->
    Info = #{
        backend => Backend,
        loaded => Loaded,
        path => Path,
        training => Training,
        checkpoint_path => CheckpointPath
    },
    {keep_state, Data, [{reply, From, Info}]};

ready({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = synapnif:create_tensor(Backend, Shape),
    {keep_state, Data, [{reply, From, Result}]};

ready({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{}) ->
    Result = synapnif:torch_create_tensor_from_list(DataList, Shape),
    {keep_state, Data, [{reply, From, Result}]};

ready(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% State: training
%% Currently training (for async training support)
training({call, From}, {train, _TrainData, _Labels, _Epochs}, Data) ->
    {keep_state, Data, [{reply, From, {error, training_in_progress}}]};

training({call, From}, {load_model, _ModelPath}, Data) ->
    {keep_state, Data, [{reply, From, {error, training_in_progress}}]};

training({call, From}, {save_checkpoint, _CheckpointPath}, Data) ->
    {keep_state, Data, [{reply, From, {error, training_in_progress}}]};

training({call, From}, {set_training_params, Params}, Data) ->
    NewData = Data#data{training_params = Params},
    {keep_state, NewData, [{reply, From, ok}]};

training({call, From}, get_model_info, Data = #data{backend = Backend, model_loaded = Loaded, 
                                                    model_path = Path, training_in_progress = Training,
                                                    checkpoint_path = CheckpointPath}) ->
    Info = #{
        backend => Backend,
        loaded => Loaded,
        path => Path,
        training => Training,
        checkpoint_path => CheckpointPath
    },
    {keep_state, Data, [{reply, From, Info}]};

training({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = synapnif:create_tensor(Backend, Shape),
    {keep_state, Data, [{reply, From, Result}]};

training({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{}) ->
    Result = synapnif:torch_create_tensor_from_list(DataList, Shape),
    {keep_state, Data, [{reply, From, Result}]};

training(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% State: saving_checkpoint
%% Currently saving a checkpoint (for async saving support)
saving_checkpoint({call, From}, {save_checkpoint, _CheckpointPath}, Data) ->
    {keep_state, Data, [{reply, From, {error, checkpoint_save_in_progress}}]};

saving_checkpoint({call, From}, {train, _TrainData, _Labels, _Epochs}, Data) ->
    {keep_state, Data, [{reply, From, {error, checkpoint_save_in_progress}}]};

saving_checkpoint({call, From}, {set_training_params, Params}, Data) ->
    NewData = Data#data{training_params = Params},
    {keep_state, NewData, [{reply, From, ok}]};

saving_checkpoint({call, From}, get_model_info, Data = #data{backend = Backend, model_loaded = Loaded, 
                                                            model_path = Path, training_in_progress = Training,
                                                            checkpoint_path = CheckpointPath}) ->
    Info = #{
        backend => Backend,
        loaded => Loaded,
        path => Path,
        training => Training,
        checkpoint_path => CheckpointPath
    },
    {keep_state, Data, [{reply, From, Info}]};

saving_checkpoint({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = synapnif:create_tensor(Backend, Shape),
    {keep_state, Data, [{reply, From, Result}]};

saving_checkpoint({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{}) ->
    Result = synapnif:torch_create_tensor_from_list(DataList, Shape),
    {keep_state, Data, [{reply, From, Result}]};

saving_checkpoint(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% Common event handler
handle_common_event({call, From}, _Request, Data) ->
    {keep_state, Data, [{reply, From, {error, unknown_request}}]};
handle_common_event(cast, _Request, Data) ->
    {keep_state, Data};
handle_common_event(info, _Info, Data) ->
    {keep_state, Data}.

terminate(_Reason, _State, _Data) ->
    ok.

code_change(_OldVsn, State, Data, _Extra) ->
    {ok, State, Data}.

%%%===================================================================
%%% Reinforcement Learning API Functions
%%%===================================================================

%% @doc Create a DQN (Deep Q-Network) model
-spec create_dqn_model(ml_train_statem(), map()) -> {ok, reference()} | {error, term()}.
create_dqn_model(StateMachine, Config) ->
    gen_statem:call(StateMachine, {create_dqn_model, Config}).

%% @doc Create a PPO (Proximal Policy Optimization) model  
-spec create_ppo_model(ml_train_statem(), map()) -> {ok, reference()} | {error, term()}.
create_ppo_model(StateMachine, Config) ->
    gen_statem:call(StateMachine, {create_ppo_model, Config}).

%% @doc Create an A3C (Asynchronous Advantage Actor-Critic) model
-spec create_a3c_model(ml_train_statem(), map()) -> {ok, reference()} | {error, term()}.
create_a3c_model(StateMachine, Config) ->
    gen_statem:call(StateMachine, {create_a3c_model, Config}).

%% @doc Perform DQN training step
-spec dqn_train_step(ml_train_statem(), reference(), list(), float()) -> ok | {error, term()}.
dqn_train_step(StateMachine, TargetModel, Experience, Gamma) ->
    gen_statem:call(StateMachine, {dqn_train_step, TargetModel, Experience, Gamma}).

%% @doc Perform PPO training step  
-spec ppo_train_step(ml_train_statem(), list(), float()) -> ok | {error, term()}.
ppo_train_step(StateMachine, Trajectories, ClipRatio) ->
    gen_statem:call(StateMachine, {ppo_train_step, Trajectories, ClipRatio}).

%% @doc Actor-critic forward pass
-spec actor_critic_forward(ml_train_statem(), reference()) -> {ok, {reference(), reference()}} | {error, term()}.
actor_critic_forward(StateMachine, StateTensor) ->
    gen_statem:call(StateMachine, {actor_critic_forward, StateTensor}).

%% @doc Create experience replay buffer
-spec create_replay_buffer(ml_train_statem(), integer()) -> {ok, reference()} | {error, term()}.
create_replay_buffer(StateMachine, Capacity) ->
    gen_statem:call(StateMachine, {create_replay_buffer, Capacity}).

%% @doc Add experience to replay buffer
-spec add_experience(ml_train_statem(), reference(), reference(), integer(), float(), reference(), boolean()) -> ok | {error, term()}.
add_experience(StateMachine, ReplayBuffer, State, Action, Reward, NextState, Done) ->
    gen_statem:call(StateMachine, {add_experience, ReplayBuffer, State, Action, Reward, NextState, Done}).

%% @doc Sample batch from replay buffer
-spec sample_batch(ml_train_statem(), reference(), integer()) -> {ok, list()} | {error, term()}.
sample_batch(StateMachine, ReplayBuffer, BatchSize) ->
    gen_statem:call(StateMachine, {sample_batch, ReplayBuffer, BatchSize}).

%%%===================================================================
%%% Transformer API Functions  
%%%===================================================================

%% @doc Create a BERT model
-spec create_bert_model(ml_train_statem(), map()) -> {ok, reference()} | {error, term()}.
create_bert_model(StateMachine, Config) ->
    gen_statem:call(StateMachine, {create_bert_model, Config}).

%% @doc Create a GPT model
-spec create_gpt_model(ml_train_statem(), map()) -> {ok, reference()} | {error, term()}.
create_gpt_model(StateMachine, Config) ->
    gen_statem:call(StateMachine, {create_gpt_model, Config}).

%% @doc Create a custom Transformer model
-spec create_transformer_model(ml_train_statem(), map()) -> {ok, reference()} | {error, term()}.
create_transformer_model(StateMachine, Config) ->
    gen_statem:call(StateMachine, {create_transformer_model, Config}).

%% @doc BERT forward pass
-spec bert_forward(ml_train_statem(), reference(), reference(), reference(), reference()) -> {ok, {reference(), reference()}} | {error, term()}.
bert_forward(StateMachine, InputIds, AttentionMask, TokenTypeIds, PositionIds) ->
    gen_statem:call(StateMachine, {bert_forward, InputIds, AttentionMask, TokenTypeIds, PositionIds}).

%% @doc GPT forward pass
-spec gpt_forward(ml_train_statem(), reference(), reference()) -> {ok, reference()} | {error, term()}.
gpt_forward(StateMachine, InputIds, AttentionMask) ->
    gen_statem:call(StateMachine, {gpt_forward, InputIds, AttentionMask}).

%% @doc Multi-head attention
-spec multi_head_attention(ml_train_statem(), reference(), reference(), reference(), integer()) -> {ok, reference()} | {error, term()}.
multi_head_attention(StateMachine, Query, Key, Value, NumHeads) ->
    gen_statem:call(StateMachine, {multi_head_attention, Query, Key, Value, NumHeads}).

%% @doc Add positional encoding
-spec add_positional_encoding(ml_train_statem(), reference(), integer(), integer()) -> {ok, reference()} | {error, term()}.
add_positional_encoding(StateMachine, InputTensor, MaxSeqLen, ModelDim) ->
    gen_statem:call(StateMachine, {add_positional_encoding, InputTensor, MaxSeqLen, ModelDim}).

%%%===================================================================
%%% Advanced Tensor Operations API Functions
%%%===================================================================

%% @doc Add two tensors
-spec tensor_add(ml_train_statem(), reference(), reference()) -> {ok, reference()} | {error, term()}.
tensor_add(StateMachine, TensorA, TensorB) ->
    gen_statem:call(StateMachine, {tensor_add, TensorA, TensorB}).

%% @doc Multiply two tensors
-spec tensor_mul(ml_train_statem(), reference(), reference()) -> {ok, reference()} | {error, term()}.
tensor_mul(StateMachine, TensorA, TensorB) ->
    gen_statem:call(StateMachine, {tensor_mul, TensorA, TensorB}).

%% @doc Linear transformation
-spec linear(ml_train_statem(), reference(), reference(), reference()) -> {ok, reference()} | {error, term()}.
linear(StateMachine, Input, Weight, Bias) ->
    gen_statem:call(StateMachine, {linear, Input, Weight, Bias}).

%% @doc 2D Convolution
-spec conv2d(ml_train_statem(), reference(), reference(), list(), list()) -> {ok, reference()} | {error, term()}.
conv2d(StateMachine, Input, Weight, Stride, Padding) ->
    gen_statem:call(StateMachine, {conv2d, Input, Weight, Stride, Padding}).

%% @doc Batch normalization
-spec batch_norm(ml_train_statem(), reference(), reference(), reference(), reference(), boolean()) -> {ok, reference()} | {error, term()}.
batch_norm(StateMachine, Input, RunningMean, RunningVar, Weight, Training) ->
    gen_statem:call(StateMachine, {batch_norm, Input, RunningMean, RunningVar, Weight, Training}).

%% @doc Layer normalization
-spec layer_norm(ml_train_statem(), reference(), reference()) -> {ok, reference()} | {error, term()}.
layer_norm(StateMachine, Input, NormParams) ->
    gen_statem:call(StateMachine, {layer_norm, Input, NormParams}).
