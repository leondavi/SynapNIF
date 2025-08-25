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
    set_training_params/2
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
    training_in_progress = false :: boolean()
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
