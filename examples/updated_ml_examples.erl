%% Updated examples demonstrating the new ML state machine architecture
-module(updated_ml_examples).

-export([
    run_prediction_examples/0,
    run_training_examples/0,
    torch_prediction_example/0,
    onnx_prediction_example/0,
    torch_training_example/0,
    onnx_training_example/0,
    checkpoint_examples/0
]).

%% Run all prediction examples
run_prediction_examples() ->
    io:format("=== PREDICTION EXAMPLES ===~n"),
    torch_prediction_example(),
    onnx_prediction_example(),
    checkpoint_examples().

%% Run all training examples  
run_training_examples() ->
    io:format("=== TRAINING EXAMPLES ===~n"),
    torch_training_example(),
    onnx_training_example().

%% PyTorch prediction example
torch_prediction_example() ->
    io:format("--- PyTorch Prediction Example ---~n"),
    {ok, PredictSM} = ml_predict_statem:start_link(torch),
    
    try
        %% Create some test tensors
        {ok, Tensor1} = ml_predict_statem:create_tensor_from_data(PredictSM, [1.0, 2.0, 3.0, 4.0], [2, 2]),
        io:format("Created PyTorch tensor: ~p~n", [Tensor1]),
        
        %% Get model info
        Info = ml_predict_statem:get_model_info(PredictSM),
        io:format("PyTorch prediction model info: ~p~n", [Info]),
        
        %% Note: To run actual prediction, you would load a model first:
        %% ok = ml_predict_statem:load_model(PredictSM, "path/to/model.pt"),
        %% {ok, Outputs} = ml_predict_statem:predict(PredictSM, [Tensor1]),
        
        io:format("PyTorch prediction example completed successfully~n")
    after
        ml_predict_statem:stop(PredictSM)
    end.

%% ONNX prediction example
onnx_prediction_example() ->
    io:format("--- ONNX Prediction Example ---~n"),
    {ok, PredictSM} = ml_predict_statem:start_link(onnx),
    
    try
        %% Create some test tensors
        {ok, Tensor1} = ml_predict_statem:create_tensor_from_data(PredictSM, [1.0, 2.0, 3.0, 4.0], [2, 2]),
        io:format("Created ONNX tensor: ~p~n", [Tensor1]),
        
        %% Get model info
        Info = ml_predict_statem:get_model_info(PredictSM),
        io:format("ONNX prediction model info: ~p~n", [Info]),
        
        %% Test checkpoint loading (should fail for ONNX)
        case ml_predict_statem:load_checkpoint(PredictSM, "dummy.pth") of
            {error, checkpoint_not_supported_for_onnx} ->
                io:format("✓ ONNX correctly rejected checkpoint loading~n");
            Other ->
                io:format("✗ Unexpected result: ~p~n", [Other])
        end,
        
        io:format("ONNX prediction example completed successfully~n")
    after
        ml_predict_statem:stop(PredictSM)
    end.

%% PyTorch training example
torch_training_example() ->
    io:format("--- PyTorch Training Example ---~n"),
    {ok, TrainSM} = ml_train_statem:start_link(torch),
    
    try
        %% Set training parameters
        Params = #{
            learning_rate => 0.001,
            batch_size => 32,
            optimizer => adam
        },
        ok = ml_train_statem:set_training_params(TrainSM, Params),
        io:format("Set training parameters: ~p~n", [Params]),
        
        %% Create training data
        {ok, TrainData} = ml_train_statem:create_tensor_from_data(TrainSM, [1.0, 2.0, 3.0, 4.0], [2, 2]),
        {ok, Labels} = ml_train_statem:create_tensor_from_data(TrainSM, [1.0, 0.0], [2]),
        io:format("Created training tensors~n"),
        
        %% Get model info
        Info = ml_train_statem:get_model_info(TrainSM),
        io:format("PyTorch training model info: ~p~n", [Info]),
        
        %% Note: To run actual training, you would load a model first:
        %% ok = ml_train_statem:load_model(TrainSM, "path/to/model.pt"),
        %% ok = ml_train_statem:train(TrainSM, [TrainData], [Labels], 10),
        %% ok = ml_train_statem:save_checkpoint(TrainSM, "checkpoint.pth"),
        
        io:format("PyTorch training example completed successfully~n")
    after
        ml_train_statem:stop(TrainSM)
    end.

%% ONNX training example (should fail)
onnx_training_example() ->
    io:format("--- ONNX Training Example ---~n"),
    case ml_train_statem:start_link(onnx) of
        {error, {error, training_not_supported_for_onnx}} ->
            io:format("✓ ONNX training correctly not supported~n");
        Other ->
            io:format("✗ Unexpected result: ~p~n", [Other])
    end.

%% Checkpoint examples
checkpoint_examples() ->
    io:format("--- Checkpoint Examples ---~n"),
    
    %% Test PyTorch checkpoint loading
    {ok, PredictSM} = ml_predict_statem:start_link(torch),
    
    try
        %% Test checkpoint from file (would work with real file)
        case ml_predict_statem:load_checkpoint(PredictSM, "nonexistent.pth") of
            {error, _} ->
                io:format("✓ Checkpoint file loading correctly failed for nonexistent file~n");
            ok ->
                io:format("Checkpoint loaded from file~n")
        end,
        
        %% Test checkpoint from message
        FakeCheckpointData = <<"fake_checkpoint_binary_data">>,
        case ml_predict_statem:load_checkpoint_from_message(PredictSM, FakeCheckpointData) of
            {error, _} ->
                io:format("✓ Checkpoint message loading correctly failed for fake data~n");
            ok ->
                io:format("Checkpoint loaded from message~n")
        end,
        
        io:format("Checkpoint examples completed~n")
    after
        ml_predict_statem:stop(PredictSM)
    end.

%% Run all examples
run_all() ->
    run_prediction_examples(),
    io:format("~n"),
    run_training_examples().
