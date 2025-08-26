%%%-------------------------------------------------------------------
%%% @doc
%%% MNIST ONNX Example
%%% 
%%% This module demonstrates MNIST digit classification using a real
%%% ONNX model downloaded from the ONNX model zoo.
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(mnist_onnx_example).

-export([run/0]).

-define(MNIST_DATA_DIR, "/tmp/synap_data/mnist").
-define(MODEL_PATH, ?MNIST_DATA_DIR ++ "/model/mnist-8.onnx").
-define(INPUT_DATA_PATH, ?MNIST_DATA_DIR ++ "/data/input_0.pb").
-define(OUTPUT_DATA_PATH, ?MNIST_DATA_DIR ++ "/data/output_0.pb").

%%%===================================================================
%%% Main Example Function
%%%===================================================================

run() ->
    logger:info("=== MNIST ONNX Classification Example ==="),
    
    %% Check if MNIST data is available
    case check_mnist_data() of
        ok ->
            run_mnist_example();
        {error, Reason} ->
            logger:error("MNIST data not available: ~p", [Reason]),
            logger:info("Please run: ./scripts/download_mnist_data.sh"),
            {error, mnist_data_not_available}
    end.

%%%===================================================================
%%% MNIST Example Implementation
%%%===================================================================

run_mnist_example() ->
    logger:info("Starting MNIST digit classification with ONNX"),
    
    try
        %% Create ONNX prediction state machine
        {ok, StateMachine} = ml_predict_statem:start_link(onnx),
        logger:info("Created ONNX state machine"),
        
        %% Load MNIST model
        case ml_predict_statem:load_model(StateMachine, ?MODEL_PATH) of
            ok ->
                logger:info("Successfully loaded MNIST model from ~s", [?MODEL_PATH]),
                run_inference_example(StateMachine);
            {error, LoadError} ->
                logger:error("Failed to load MNIST model: ~p", [LoadError]),
                ml_predict_statem:stop(StateMachine),
                {error, model_load_failed}
        end
    catch
        Error:Reason:Stacktrace ->
            logger:error("Exception in MNIST example: ~p:~p", [Error, Reason]),
            logger:debug("Stacktrace: ~p", [Stacktrace]),
            {error, {exception, Error, Reason}}
    end.

run_inference_example(StateMachine) ->
    logger:info("Running MNIST inference example"),
    
    try
        %% Load and parse input data
        case load_input_tensor() of
            {ok, InputTensor} ->
                logger:info("Loaded input tensor for inference"),
                
                %% Run prediction
                case ml_predict_statem:predict(StateMachine, [InputTensor]) of
                    {ok, Outputs} ->
                        logger:info("Prediction successful!"),
                        analyze_prediction_results(Outputs),
                        
                        %% Compare with expected output if available
                        compare_with_expected_output(Outputs),
                        
                        ml_predict_statem:stop(StateMachine),
                        {ok, prediction_completed};
                    {error, PredError} ->
                        logger:error("Prediction failed: ~p", [PredError]),
                        ml_predict_statem:stop(StateMachine),
                        {error, prediction_failed}
                end;
            {error, TensorError} ->
                logger:error("Failed to load input tensor: ~p", [TensorError]),
                ml_predict_statem:stop(StateMachine),
                {error, tensor_load_failed}
        end
    catch
        Error:Reason:Stacktrace ->
            logger:error("Exception during inference: ~p:~p", [Error, Reason]),
            logger:debug("Stacktrace: ~p", [Stacktrace]),
            ml_predict_statem:stop(StateMachine),
            {error, {inference_exception, Error, Reason}}
    end.

%%%===================================================================
%%% Helper Functions
%%%===================================================================

check_mnist_data() ->
    %% Check if all required files exist
    RequiredFiles = [?MODEL_PATH, ?INPUT_DATA_PATH, ?OUTPUT_DATA_PATH],
    
    MissingFiles = lists:filter(fun(File) ->
        not filelib:is_regular(File)
    end, RequiredFiles),
    
    case MissingFiles of
        [] ->
            logger:info("All MNIST data files found"),
            ok;
        _ ->
            logger:warning("Missing MNIST data files: ~p", [MissingFiles]),
            {error, {missing_files, MissingFiles}}
    end.

load_input_tensor() ->
    logger:info("Loading input tensor from protobuf data"),
    
    try
        %% Read the protobuf file
        case file:read_file(?INPUT_DATA_PATH) of
            {ok, ProtobufData} ->
                logger:info("Read protobuf data (~p bytes)", [byte_size(ProtobufData)]),
                
                %% For now, create a mock tensor since we need protobuf parsing
                %% In a real implementation, you would parse the protobuf data
                %% to extract the actual tensor data
                create_mock_mnist_tensor();
            {error, FileError} ->
                logger:error("Failed to read input data file: ~p", [FileError]),
                {error, {file_read_error, FileError}}
        end
    catch
        Error:Reason ->
            logger:error("Exception while loading tensor: ~p:~p", [Error, Reason]),
            {error, {tensor_load_exception, Error, Reason}}
    end.

create_mock_mnist_tensor() ->
    logger:info("Creating mock MNIST input tensor (28x28 grayscale image)"),
    
    %% Create a simple pattern that resembles a digit
    %% This creates a simple "8"-like pattern for demonstration
    ImageData = create_digit_pattern(),
    
    %% MNIST model expects input shape: [1, 1, 28, 28] (batch, channel, height, width)
    Shape = [1, 1, 28, 28],
    
    case onnx_tensor:from_list(ImageData, Shape) of
        {ok, Tensor} ->
            logger:info("Created MNIST input tensor with shape ~p", [Shape]),
            {ok, Tensor};
        {error, TensorError} ->
            logger:error("Failed to create tensor: ~p", [TensorError]),
            {error, {tensor_creation_error, TensorError}}
    end.

create_digit_pattern() ->
    %% Create a 28x28 pattern that resembles the digit "8"
    %% Values should be between 0.0 and 1.0 (normalized pixel values)
    Pattern = [
        % Top circle of "8"
        [0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0],
        [0,0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0,0,0],
        [0,0,0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0,0,0],
        [0,0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0,0],
        [0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0],
        [0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0],
        [0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0],
        [0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0],
        [0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0],
        [0,0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0],
        [0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0],
        [0,0,0,0,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0],
        [0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0],
        % Middle section
        [0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0],
        [0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0],
        [0,0,0,0,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0,0,0],
        [0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0,0],
        [0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0],
        [0,0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0],
        [0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0],
        [0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0],
        [0,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0],
        [0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0],
        [0,0,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,0,0],
        [0,0,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,0,0],
        [0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],
        [0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0]
    ],
    
    %% Flatten the pattern and convert to float
    lists:flatten([[float(Pixel) || Pixel <- Row] || Row <- Pattern]).

analyze_prediction_results(Outputs) ->
    logger:info("Analyzing prediction results"),
    
    case Outputs of
        [OutputTensor] ->
            %% Get the output data
            case onnx_tensor:to_list(OutputTensor) of
                {ok, Probabilities} ->
                    logger:info("Model output probabilities (length: ~p)", [length(Probabilities)]),
                    
                    %% Find the predicted digit (highest probability)
                    {PredictedDigit, MaxProb} = find_max_probability(Probabilities),
                    
                    logger:info("Predicted digit: ~p (confidence: ~.4f)", [PredictedDigit, MaxProb]),
                    
                    %% Log top 3 predictions
                    TopPredictions = get_top_predictions(Probabilities, 3),
                    logger:info("Top 3 predictions:"),
                    lists:foreach(fun({Digit, Prob}) ->
                        logger:info("  Digit ~p: ~.4f", [Digit, Prob])
                    end, TopPredictions);
                {error, TensorError} ->
                    logger:error("Failed to extract output data: ~p", [TensorError])
            end;
        _ ->
            logger:warning("Unexpected number of outputs: ~p", [length(Outputs)])
    end.

find_max_probability(Probabilities) ->
    IndexedProbs = lists:zip(lists:seq(0, length(Probabilities) - 1), Probabilities),
    {MaxDigit, MaxProb} = lists:foldl(fun({Digit, Prob}, {CurrDigit, CurrProb}) ->
        case Prob > CurrProb of
            true -> {Digit, Prob};
            false -> {CurrDigit, CurrProb}
        end
    end, {-1, -1.0}, IndexedProbs),
    {MaxDigit, MaxProb}.

get_top_predictions(Probabilities, N) ->
    IndexedProbs = lists:zip(lists:seq(0, length(Probabilities) - 1), Probabilities),
    SortedProbs = lists:sort(fun({_, P1}, {_, P2}) -> P1 >= P2 end, IndexedProbs),
    lists:sublist(SortedProbs, N).

compare_with_expected_output(Outputs) ->
    logger:info("Attempting to compare with expected output"),
    
    case file:read_file(?OUTPUT_DATA_PATH) of
        {ok, ExpectedData} ->
            logger:info("Read expected output data (~p bytes)", [byte_size(ExpectedData)]),
            logger:info("Note: Protobuf parsing would be needed for exact comparison");
        {error, FileError} ->
            logger:warning("Could not read expected output: ~p", [FileError])
    end.

%%%===================================================================
%%% Additional Utility Functions
%%%===================================================================

%% Function to visualize the mock digit pattern (for debugging)
visualize_pattern() ->
    Pattern = create_digit_pattern(),
    logger:info("MNIST digit pattern visualization:"),
    visualize_28x28_pattern(Pattern).

visualize_28x28_pattern(Data) ->
    visualize_pattern_rows(Data, 28, 0).

visualize_pattern_rows([], _, _) ->
    ok;
visualize_pattern_rows(Data, Width, Row) ->
    {RowData, RestData} = lists:split(Width, Data),
    RowStr = lists:map(fun(X) ->
        case X > 0.5 of
            true -> $#;
            false -> $ 
        end
    end, RowData),
    logger:info("Row ~2p: ~s", [Row, RowStr]),
    visualize_pattern_rows(RestData, Width, Row + 1).
