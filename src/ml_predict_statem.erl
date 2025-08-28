-module(ml_predict_statem).
-behaviour(gen_statem).

%% API
-export([
    start_link/1,
    start_link/2,
    stop/1,
    load_model/2,
    load_checkpoint/2,
    load_checkpoint_from_message/2,
    predict/2,
    get_model_info/1,
    create_tensor/2,
    create_tensor_from_data/3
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
    predicting/3
]).

-record(data, {
    backend :: torch | onnx,
    model_ref :: reference() | undefined,
    model_path :: string() | undefined,
    model_loaded = false :: boolean(),
    last_error :: string() | undefined,
    checkpoint_path :: string() | undefined,
    prediction_in_progress = false :: boolean()
}).

-type backend() :: torch | onnx.
-type ml_predict_statem() :: pid().

%% API Functions

%% @doc Start the ML prediction state machine
-spec start_link(Backend :: backend()) -> {ok, ml_predict_statem()} | {error, term()}.
start_link(Backend) ->
    gen_statem:start_link(?MODULE, [Backend], []).

%% @doc Start the ML prediction state machine with name
-spec start_link(Name :: atom(), Backend :: backend()) -> {ok, ml_predict_statem()} | {error, term()}.
start_link(Name, Backend) ->
    gen_statem:start_link({local, Name}, ?MODULE, [Backend], []).

%% @doc Stop the state machine
-spec stop(StateMachine :: ml_predict_statem()) -> ok.
stop(StateMachine) ->
    gen_statem:stop(StateMachine).

%% @doc Load a model from file
-spec load_model(StateMachine :: ml_predict_statem(), ModelPath :: string()) -> 
    ok | {error, term()}.
load_model(StateMachine, ModelPath) ->
    gen_statem:call(StateMachine, {load_model, ModelPath}).

%% @doc Load a checkpoint from file
-spec load_checkpoint(StateMachine :: ml_predict_statem(), CheckpointPath :: string()) -> 
    ok | {error, term()}.
load_checkpoint(StateMachine, CheckpointPath) ->
    gen_statem:call(StateMachine, {load_checkpoint, CheckpointPath}).

%% @doc Load checkpoint from binary message
-spec load_checkpoint_from_message(StateMachine :: ml_predict_statem(), CheckpointData :: binary()) -> 
    ok | {error, term()}.
load_checkpoint_from_message(StateMachine, CheckpointData) ->
    gen_statem:call(StateMachine, {load_checkpoint_from_message, CheckpointData}).

%% @doc Run prediction
-spec predict(StateMachine :: ml_predict_statem(), Inputs :: [reference()]) -> 
    {ok, [reference()]} | {error, term()}.
predict(StateMachine, Inputs) ->
    gen_statem:call(StateMachine, {predict, Inputs}).

%% @doc Get model information
-spec get_model_info(StateMachine :: ml_predict_statem()) -> 
    #{backend => backend(), loaded => boolean(), path => string() | undefined,
      predicting => boolean(), checkpoint_path => string() | undefined}.
get_model_info(StateMachine) ->
    gen_statem:call(StateMachine, get_model_info).

%% @doc Create a tensor with the model's backend
-spec create_tensor(StateMachine :: ml_predict_statem(), Shape :: [integer()]) -> 
    {ok, reference()} | {error, term()}.
create_tensor(StateMachine, Shape) ->
    gen_statem:call(StateMachine, {create_tensor, Shape}).

%% @doc Create a tensor from data
-spec create_tensor_from_data(StateMachine :: ml_predict_statem(), Data :: [number()], Shape :: [integer()]) -> 
    {ok, reference()} | {error, term()}.
create_tensor_from_data(StateMachine, Data, Shape) ->
    gen_statem:call(StateMachine, {create_tensor_from_data, Data, Shape}).

%% gen_statem callbacks

init([Backend]) ->
    case synapnif:create_model(Backend) of
        {ok, ModelRef} ->
            Data = #data{
                backend = Backend,
                model_ref = ModelRef
            },
            {ok, idle, Data};
        {error, Reason} ->
            {stop, {failed_to_create_model, Reason}}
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

idle({call, From}, {load_checkpoint, CheckpointPath}, Data = #data{model_ref = ModelRef, backend = Backend}) ->
    case Backend of
        torch ->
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
        onnx ->
            % ONNX doesn't support checkpoint loading
            {keep_state, Data, [{reply, From, {error, checkpoint_not_supported_for_onnx}}]}
    end;

idle({call, From}, {load_checkpoint_from_message, CheckpointData}, Data = #data{model_ref = ModelRef, backend = Backend}) ->
    case Backend of
        torch ->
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
        onnx ->
            % ONNX doesn't support checkpoint loading
            {keep_state, Data, [{reply, From, {error, checkpoint_not_supported_for_onnx}}]}
    end;

idle({call, From}, {predict, _Inputs}, Data) ->
    {keep_state, Data, [{reply, From, {error, model_not_loaded}}]};

idle({call, From}, get_model_info, Data = #data{backend = Backend, model_loaded = Loaded, 
                                                model_path = Path, prediction_in_progress = Predicting,
                                                checkpoint_path = CheckpointPath}) ->
    Info = #{
        backend => Backend,
        loaded => Loaded,
        path => Path,
        predicting => Predicting,
        checkpoint_path => CheckpointPath
    },
    {keep_state, Data, [{reply, From, Info}]};

idle({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = case Backend of
        torch -> synapnif:create_zeros_tensor(Shape);
        onnx -> 
            % Calculate total size and create zeros data for ONNX
            Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
            ZerosData = lists:duplicate(Size, 0.0),
            synapnif:onnx_create_tensor(ZerosData, Shape, float32)
    end,
    {keep_state, Data, [{reply, From, Result}]};

idle({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{backend = Backend}) ->
    Result = case Backend of
        torch -> synapnif:torch_create_tensor_from_list(DataList, Shape);
        onnx -> synapnif:onnx_create_tensor(DataList, Shape, float32)
    end,
    {keep_state, Data, [{reply, From, Result}]};

idle(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% State: loading
%% Currently loading a model (for future async loading support)
loading({call, From}, {load_model, _ModelPath}, Data) ->
    {keep_state, Data, [{reply, From, {error, already_loading}}]};

loading({call, From}, {predict, _Inputs}, Data) ->
    {keep_state, Data, [{reply, From, {error, model_loading}}]};

loading({call, From}, get_model_info, Data = #data{backend = Backend, prediction_in_progress = Predicting}) ->
    Info = #{
        backend => Backend,
        loaded => false,
        path => undefined,
        predicting => Predicting,
        checkpoint_path => undefined
    },
    {keep_state, Data, [{reply, From, Info}]};

loading({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = case Backend of
        torch -> synapnif:create_zeros_tensor(Shape);
        onnx -> 
            % Calculate total size and create zeros data for ONNX
            Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
            ZerosData = lists:duplicate(Size, 0.0),
            synapnif:onnx_create_tensor(ZerosData, Shape, float32)
    end,
    {keep_state, Data, [{reply, From, Result}]};

loading({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{backend = Backend}) ->
    Result = case Backend of
        torch -> synapnif:torch_create_tensor_from_list(DataList, Shape);
        onnx -> synapnif:onnx_create_tensor(DataList, Shape, float32)
    end,
    {keep_state, Data, [{reply, From, Result}]};

loading(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% State: ready
%% Model is loaded and ready for prediction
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

ready({call, From}, {load_checkpoint, CheckpointPath}, Data = #data{model_ref = ModelRef, backend = Backend}) ->
    case Backend of
        torch ->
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
        onnx ->
            {keep_state, Data, [{reply, From, {error, checkpoint_not_supported_for_onnx}}]}
    end;

ready({call, From}, {load_checkpoint_from_message, CheckpointData}, Data = #data{model_ref = ModelRef, backend = Backend}) ->
    case Backend of
        torch ->
            case synapnif:torch_load_checkpoint_from_binary(ModelRef, CheckpointData) of
                ok ->
                    NewData = Data#data{last_error = undefined},
                    {keep_state, NewData, [{reply, From, ok}]};
                {error, Reason} ->
                    NewData = Data#data{last_error = Reason},
                    {keep_state, NewData, [{reply, From, {error, Reason}}]}
            end;
        onnx ->
            {keep_state, Data, [{reply, From, {error, checkpoint_not_supported_for_onnx}}]}
    end;

ready({call, From}, {predict, Inputs}, Data = #data{model_ref = ModelRef}) ->
    case synapnif:predict(ModelRef, Inputs) of
        {ok, Outputs} ->
            {keep_state, Data, [{reply, From, {ok, Outputs}}]};
        {error, Reason} ->
            NewData = Data#data{last_error = Reason},
            {keep_state, NewData, [{reply, From, {error, Reason}}]}
    end;

ready({call, From}, get_model_info, Data = #data{backend = Backend, model_loaded = Loaded, 
                                                 model_path = Path, prediction_in_progress = Predicting,
                                                 checkpoint_path = CheckpointPath}) ->
    Info = #{
        backend => Backend,
        loaded => Loaded,
        path => Path,
        predicting => Predicting,
        checkpoint_path => CheckpointPath
    },
    {keep_state, Data, [{reply, From, Info}]};

ready({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = case Backend of
        torch -> synapnif:create_zeros_tensor(Shape);
        onnx -> 
            % Calculate total size and create zeros data for ONNX
            Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
            ZerosData = lists:duplicate(Size, 0.0),
            synapnif:onnx_create_tensor(ZerosData, Shape, float32)
    end,
    {keep_state, Data, [{reply, From, Result}]};

ready({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{backend = Backend}) ->
    Result = case Backend of
        torch -> synapnif:torch_create_tensor_from_list(DataList, Shape);
        onnx -> synapnif:onnx_create_tensor(DataList, Shape, float32)
    end,
    {keep_state, Data, [{reply, From, Result}]};

ready(EventType, EventContent, Data) ->
    handle_common_event(EventType, EventContent, Data).

%% State: predicting
%% Currently running a prediction (for future async prediction support)
predicting({call, From}, {predict, _Inputs}, Data) ->
    {keep_state, Data, [{reply, From, {error, prediction_in_progress}}]};

predicting({call, From}, {load_model, _ModelPath}, Data) ->
    {keep_state, Data, [{reply, From, {error, prediction_in_progress}}]};

predicting({call, From}, {load_checkpoint, _CheckpointPath}, Data) ->
    {keep_state, Data, [{reply, From, {error, prediction_in_progress}}]};

predicting({call, From}, get_model_info, Data = #data{backend = Backend, model_loaded = Loaded, 
                                                      model_path = Path, prediction_in_progress = Predicting,
                                                      checkpoint_path = CheckpointPath}) ->
    Info = #{
        backend => Backend,
        loaded => Loaded,
        path => Path,
        predicting => Predicting,
        checkpoint_path => CheckpointPath
    },
    {keep_state, Data, [{reply, From, Info}]};

predicting({call, From}, {create_tensor, Shape}, Data = #data{backend = Backend}) ->
    Result = synapnif:create_tensor(Backend, Shape),
    {keep_state, Data, [{reply, From, Result}]};

predicting({call, From}, {create_tensor_from_data, DataList, Shape}, Data = #data{backend = Backend}) ->
    Result = case Backend of
        torch -> synapnif:torch_create_tensor_from_list(DataList, Shape);
        onnx -> synapnif:onnx_create_tensor_from_list(DataList, Shape)
    end,
    {keep_state, Data, [{reply, From, Result}]};

predicting(EventType, EventContent, Data) ->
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
