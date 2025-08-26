%%%-------------------------------------------------------------------
%%% @doc
%%% State Machine Examples
%%% 
%%% This module demonstrates how to use the ML state machines for
%%% training and prediction with both PyTorch and ONNX backends.
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(statem_examples).

-export([
    test_training/0,
    test_training_onnx/0,
    test_prediction_torch/0,
    test_prediction_onnx/0,
    test_checkpoint_from_message/0,
    run_all_tests/0
]).

%%%===================================================================
%%% Examples
%%%===================================================================

%% Example usage of the new ML state machines

%% Training example with PyTorch (checkpoints supported)
test_training() ->
    %% Start training state machine for PyTorch
    {ok, TrainPid} = ml_train_statem:start_link(torch),
    
    %% Set training parameters
    TrainingParams = #{
        learning_rate => 0.001,
        batch_size => 32,
        optimizer => adam
    },
    ok = ml_train_statem:set_training_params(TrainPid, TrainingParams),
    
    %% Load model or checkpoint
    case ml_train_statem:load_checkpoint(TrainPid, "model_checkpoint.pth") of
        ok -> 
            io:format("Loaded from checkpoint~n");
        {error, _} ->
            %% If no checkpoint, load base model
            ok = ml_train_statem:load_model(TrainPid, "base_model.pth"),
            io:format("Loaded base model~n")
    end,
    
    %% Create training data (example)
    {ok, TrainData} = ml_train_statem:create_tensor_from_data(TrainPid, [1,2,3,4], [2,2]),
    {ok, Labels} = ml_train_statem:create_tensor_from_data(TrainPid, [1,0], [2]),
    
    %% Train the model
    ok = ml_train_statem:train(TrainPid, [TrainData], [Labels], 10),
    io:format("Training completed~n"),
    
    %% Save checkpoint
    ok = ml_train_statem:save_checkpoint(TrainPid, "new_checkpoint.pth"),
    io:format("Checkpoint saved~n"),
    
    %% Stop training
    ml_train_statem:stop(TrainPid).

%% Training example with ONNX (not supported)
test_training_onnx() ->
    %% This should return an error
    case ml_train_statem:start_link(onnx) of
        {error, {error, training_not_supported_for_onnx}} ->
            io:format("ONNX training correctly not supported~n");
        Other ->
            io:format("Unexpected result: ~p~n", [Other])
    end.

%% Prediction example with PyTorch (checkpoints supported)
test_prediction_torch() ->
    %% Start prediction state machine for PyTorch
    {ok, PredictPid} = ml_predict_statem:start_link(torch),
    
    %% Load from checkpoint
    case ml_predict_statem:load_checkpoint(PredictPid, "trained_model.pth") of
        ok ->
            io:format("Loaded model from checkpoint~n");
        {error, _} ->
            %% Fallback to regular model
            ok = ml_predict_statem:load_model(PredictPid, "model.pth"),
            io:format("Loaded regular model~n")
    end,
    
    %% Create input data
    {ok, Input} = ml_predict_statem:create_tensor_from_data(PredictPid, [1,2,3,4], [2,2]),
    
    %% Run prediction
    {ok, Outputs} = ml_predict_statem:predict(PredictPid, [Input]),
    io:format("Prediction completed, outputs: ~p~n", [Outputs]),
    
    %% Stop prediction
    ml_predict_statem:stop(PredictPid).

%% Prediction example with ONNX (checkpoints not supported)
test_prediction_onnx() ->
    %% Start prediction state machine for ONNX
    {ok, PredictPid} = ml_predict_statem:start_link(onnx),
    
    %% Try to load checkpoint (should fail)
    case ml_predict_statem:load_checkpoint(PredictPid, "model.onnx") of
        {error, checkpoint_not_supported_for_onnx} ->
            io:format("ONNX checkpoint loading correctly not supported~n");
        Other ->
            io:format("Unexpected result: ~p~n", [Other])
    end,
    
    %% Load regular ONNX model
    ok = ml_predict_statem:load_model(PredictPid, "model.onnx"),
    io:format("Loaded ONNX model~n"),
    
    %% Create input data
    {ok, Input} = ml_predict_statem:create_tensor_from_data(PredictPid, [1,2,3,4], [2,2]),
    
    %% Run prediction
    {ok, Outputs} = ml_predict_statem:predict(PredictPid, [Input]),
    io:format("ONNX prediction completed, outputs: ~p~n", [Outputs]),
    
    %% Stop prediction
    ml_predict_statem:stop(PredictPid).

%% Example of loading checkpoint from message
test_checkpoint_from_message() ->
    {ok, PredictPid} = ml_predict_statem:start_link(torch),
    
    %% Simulate receiving checkpoint data from network/message
    CheckpointData = <<"binary_checkpoint_data">>,
    
    case ml_predict_statem:load_checkpoint_from_message(PredictPid, CheckpointData) of
        ok ->
            io:format("Successfully loaded checkpoint from message~n");
        {error, Reason} ->
            io:format("Failed to load checkpoint from message: ~p~n", [Reason])
    end,
    
    ml_predict_statem:stop(PredictPid).

%% Run all tests
run_all_tests() ->
    io:format("=== Testing Training State Machine ===~n"),
    test_training(),
    test_training_onnx(),
    
    io:format("~n=== Testing Prediction State Machine ===~n"),
    test_prediction_torch(),
    test_prediction_onnx(),
    
    io:format("~n=== Testing Checkpoint from Message ===~n"),
    test_checkpoint_from_message().
