%%%-------------------------------------------------------------------
%%% @doc
%%% SynapNIF ONNX NIF Module
%%% 
%%% This module provides Erlang NIF bindings for ONNX Runtime operations.
%%% Based on nifinity guide patterns that actually work.
%%% 
%%% Key patterns:
%%% - All exports must match C++ function table exactly
%%% - Proper error handling and validation
%%% - Safe memory management
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(synap_onnx_nif).

%% API exports - CRITICAL: Must match C++ function table exactly
-export([
    % Model management
    load_model/1,
    unload_model/1,
    get_model_info/1,
    
    % Session management
    create_session/2,
    destroy_session/1,
    
    % Inference
    run_inference/3,
    predict/2,
    
    % Model inspection
    get_input_names/1,
    get_output_names/1,
    get_input_shape/2,
    get_output_shape/2,
    
    % Tensor operations
    create_tensor/3,
    tensor_to_list/1,
    tensor_shape/1,
    
    % Utilities
    test_onnx/0,
    get_onnx_version/0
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
%% @doc Load an ONNX model from file
%% @spec load_model(ModelPath :: binary() | string()) -> 
%%       {ok, ModelRef :: reference()} | {error, Reason :: binary()}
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
%% @doc Unload an ONNX model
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
%% @doc Create an inference session
%% @spec create_session(ModelRef :: reference(), Options :: map()) -> 
%%       {ok, SessionRef :: reference()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec create_session(reference(), map()) -> {ok, reference()} | {error, binary()}.
create_session(_ModelRef, _Options) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Destroy an inference session
%% @spec destroy_session(SessionRef :: reference()) -> 
%%       ok | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec destroy_session(reference()) -> ok | {error, binary()}.
destroy_session(_SessionRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Run inference with session and input data
%% @spec run_inference(SessionRef :: reference(), InputNames :: list(), 
%%                     InputData :: list()) -> 
%%       {ok, OutputData :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec run_inference(reference(), list(), list()) -> {ok, list()} | {error, binary()}.
run_inference(_SessionRef, _InputNames, _InputData) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Make prediction with model and input data
%% @spec predict(ModelRef :: reference(), InputData :: list()) -> 
%%       {ok, OutputData :: list()} | {error, binary()}
%%--------------------------------------------------------------------
-spec predict(reference(), list()) -> {ok, list()} | {error, binary()}.
predict(_ModelRef, _InputData) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get input names for a model
%% @spec get_input_names(ModelRef :: reference()) -> 
%%       {ok, Names :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec get_input_names(reference()) -> {ok, list()} | {error, binary()}.
get_input_names(_ModelRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get output names for a model
%% @spec get_output_names(ModelRef :: reference()) -> 
%%       {ok, Names :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec get_output_names(reference()) -> {ok, list()} | {error, binary()}.
get_output_names(_ModelRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get input shape for a specific input
%% @spec get_input_shape(ModelRef :: reference(), InputName :: binary()) -> 
%%       {ok, Shape :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec get_input_shape(reference(), binary()) -> {ok, list()} | {error, binary()}.
get_input_shape(_ModelRef, _InputName) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get output shape for a specific output
%% @spec get_output_shape(ModelRef :: reference(), OutputName :: binary()) -> 
%%       {ok, Shape :: list()} | {error, Reason :: binary()}
%%--------------------------------------------------------------------
-spec get_output_shape(reference(), binary()) -> {ok, list()} | {error, binary()}.
get_output_shape(_ModelRef, _OutputName) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Test ONNX functionality
%% @spec test_onnx() -> {ok, binary()} | {error, binary()}
%%--------------------------------------------------------------------
-spec test_onnx() -> {ok, binary()} | {error, binary()}.
test_onnx() ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get ONNX Runtime version
%% @spec get_onnx_version() -> {ok, binary()} | {error, binary()}
%%--------------------------------------------------------------------
-spec get_onnx_version() -> {ok, binary()} | {error, binary()}.
get_onnx_version() ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Create ONNX tensor from data and shape
%% @spec create_tensor(list(), list(), atom()) -> {ok, reference()} | {error, binary()}
%%--------------------------------------------------------------------
-spec create_tensor(list(), list(), atom()) -> {ok, reference()} | {error, binary()}.
create_tensor(_Data, _Shape, _DataType) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Convert ONNX tensor to list
%% @spec tensor_to_list(reference()) -> {ok, list()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tensor_to_list(reference()) -> {ok, list()} | {error, binary()}.
tensor_to_list(_TensorRef) ->
    erlang:nif_error("NIF library not loaded").

%%--------------------------------------------------------------------
%% @doc Get ONNX tensor shape
%% @spec tensor_shape(reference()) -> {ok, list()} | {error, binary()}
%%--------------------------------------------------------------------
-spec tensor_shape(reference()) -> {ok, list()} | {error, binary()}.
tensor_shape(_TensorRef) ->
    erlang:nif_error("NIF library not loaded").

%%%===================================================================
%%% Internal functions
%%%===================================================================

%%--------------------------------------------------------------------
%% @doc Load the NIF library
%%--------------------------------------------------------------------
init() ->
    SoName = case code:priv_dir(synapnif) of
        {error, bad_name} ->
            case filelib:is_dir(filename:join(["..", priv])) of
                true ->
                    filename:join(["..", priv, "synap_onnx_nif"]);
                _ ->
                    filename:join([priv, "synap_onnx_nif"])
            end;
        Dir ->
            filename:join(Dir, "synap_onnx_nif")
    end,
    erlang:load_nif(SoName, 0).
