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
    tensor_shape/1,
    tensor_data/1,
    
    % PyTorch training operations
    torch_train/5,
    torch_train_async/5,
    torch_save_checkpoint/2,
    torch_load_checkpoint/2,
    torch_load_checkpoint_from_binary/2,
    torch_create_tensor_from_list/2,
    torch_set_training_mode/2,
    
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
    synap_torch_nif:tensor_data(TensorRef).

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
