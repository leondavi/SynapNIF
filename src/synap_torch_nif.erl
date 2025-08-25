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
    create_tensor_from_list/2,
    tensor_shape/1,
    tensor_data/1,
    
    % Inference
    forward/2,
    predict/2,
    
    % Training operations
    train/5,
    set_training_mode/2,
    save_checkpoint/2,
    load_checkpoint/2,
    load_checkpoint_from_binary/2,
    
    % Utilities
    test_torch/0,
    get_torch_version/0
]).

%% NIF loading
-on_load(init/0).

%%%===================================================================
%%% API functions
%%%===================================================================

%%--------------------------------------------------------------------
%% @doc Load a PyTorch model from file
%% @spec load_model(ModelPath :: binary()) -> 
%%       {ok, ModelRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec load_model(binary()) -> {ok, reference()} | {error, binary()}.
load_model(_ModelPath) ->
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
