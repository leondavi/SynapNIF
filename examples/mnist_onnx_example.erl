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

%%%===================================================================
%%% Main Example Function
%%%===================================================================

run() ->
    io:format("=== MNIST ONNX Classification Example ===~n"),
    
    %% Check if MNIST data is available
    case check_mnist_data() of
        ok ->
            run_mnist_example();
        {error, Reason} ->
            io:format("❌ MNIST data not available: ~p~n", [Reason]),
            io:format("📥 Please run: ./scripts/download_mnist_data.sh~n"),
            {error, mnist_data_not_available}
    end.

%%%===================================================================
%%% MNIST Example Implementation
%%%===================================================================

run_mnist_example() ->
    io:format("🧠 Starting MNIST digit classification with ONNX~n"),
    
    try
        %% Test ONNX Runtime version
        {ok, Version} = synap_onnx_nif:get_onnx_version(),
        io:format("🔧 ONNX Runtime version: ~s~n", [Version]),
        
        %% Load MNIST model
        case synap_onnx_nif:load_model(list_to_binary(?MODEL_PATH)) of
            {ok, Model} ->
                io:format("✅ MNIST model loaded successfully~n"),
                
                %% Get model information
                case synap_onnx_nif:get_model_info(Model) of
                    {ok, ModelInfo} ->
                        io:format("📋 Model info: ~p~n", [ModelInfo]);
                    {error, InfoError} ->
                        io:format("⚠️  Model info error: ~p~n", [InfoError])
                end,
                
                %% Get input and output names
                get_model_metadata(Model),
                
                %% Create inference session
                case synap_onnx_nif:create_session(Model, []) of
                    {ok, Session} ->
                        io:format("✅ Inference session created~n"),
                        
                        %% Run example inference (simulated)
                        run_inference_example(Session),
                        
                        %% Clean up session
                        case synap_onnx_nif:destroy_session(Session) of
                            ok ->
                                io:format("🗑️  Session destroyed~n");
                            {error, DestroyError} ->
                                io:format("⚠️  Session destroy error: ~p~n", [DestroyError])
                        end;
                    {error, SessionError} ->
                        io:format("❌ Failed to create session: ~p~n", [SessionError])
                end,
                
                %% Unload model
                case synap_onnx_nif:unload_model(Model) of
                    ok ->
                        io:format("✅ MNIST model unloaded~n");
                    {error, UnloadError} ->
                        io:format("⚠️  Model unload error: ~p~n", [UnloadError])
                end,
                
                io:format("✅ MNIST ONNX example completed successfully!~n");
                
            {error, LoadError} ->
                io:format("❌ Failed to load MNIST model: ~p~n", [LoadError]),
                io:format("📥 Make sure the model file exists at: ~s~n", [?MODEL_PATH]),
                {error, model_load_failed}
        end
        
    catch
        Class:Reason:Stacktrace ->
            io:format("💥 Exception in MNIST example: ~p:~p~n", [Class, Reason]),
            io:format("📊 Stacktrace: ~p~n", [Stacktrace]),
            {error, {exception, Class, Reason}}
    end.

%%%===================================================================
%%% Helper Functions
%%%===================================================================

get_model_metadata(Model) ->
    %% Get input names
    case synap_onnx_nif:get_input_names(Model) of
        {ok, InputNames} ->
            io:format("📥 Model input names: ~p~n", [InputNames]);
        {error, InputError} ->
            io:format("⚠️  Input names error: ~p~n", [InputError])
    end,
    
    %% Get output names  
    case synap_onnx_nif:get_output_names(Model) of
        {ok, OutputNames} ->
            io:format("📤 Model output names: ~p~n", [OutputNames]);
        {error, OutputError} ->
            io:format("⚠️  Output names error: ~p~n", [OutputError])
    end.

run_inference_example(Session) ->
    io:format("🔄 Running inference example...~n"),
    
    try
        %% Create mock MNIST input tensor (28x28 image, batch size 1)
        %% In real usage, this would be actual image data from MNIST dataset
        MockImageData = create_mock_mnist_tensor(),
        
        io:format("📊 Created mock MNIST tensor (1x1x28x28)~n"),
        
        %% Extract the actual data from the mock tensor map
        InputData = maps:get(data, MockImageData),
        
        %% Run actual inference
        case synap_onnx_nif:run_inference(Session, [], InputData) of
            {ok, Outputs} ->
                io:format("✅ Inference completed successfully!~n"),
                io:format("📈 Raw model outputs: ~p~n", [Outputs]),
                
                %% Process outputs to get predicted digit
                PredictedDigit = process_mnist_output(Outputs),
                io:format("🎯 Predicted digit: ~p~n", [PredictedDigit]),
                
                {ok, PredictedDigit};
                
            {error, InferenceError} ->
                io:format("❌ Inference failed: ~p~n", [InferenceError]),
                {error, inference_failed}
        end
        
    catch
        Class:Reason:Stacktrace ->
            io:format("� Exception during inference: ~p:~p~n", [Class, Reason]),
            io:format("📊 Stacktrace: ~p~n", [Stacktrace]),
            {error, {inference_exception, Class, Reason}}
    end.

check_mnist_data() ->
    case filelib:is_file(?MODEL_PATH) of
        true ->
            io:format("✅ MNIST model found at: ~s~n", [?MODEL_PATH]),
            ok;
        false ->
            io:format("❌ MNIST model not found at: ~s~n", [?MODEL_PATH]),
            {error, model_file_not_found}
    end.

%%%===================================================================
%%% Tensor and Inference Helper Functions
%%%===================================================================

create_mock_mnist_tensor() ->
    %% Create a mock 28x28 MNIST image with some pattern
    %% Real implementation would load actual MNIST image data
    
    %% Create a simple pattern that looks like the digit "0"
    %% This is a 1x1x28x28 tensor (batch_size=1, channels=1, height=28, width=28)
    ImageSize = 28,
    TotalSize = ImageSize * ImageSize,
    
    %% Create a simple circular pattern to simulate digit "0"
    ImageData = lists:foldl(fun(I, Acc) ->
        Row = I div ImageSize,
        Col = I rem ImageSize,
        
        %% Create a rough circle pattern
        CenterRow = ImageSize div 2,
        CenterCol = ImageSize div 2,
        DistanceFromCenter = math:sqrt(math:pow(Row - CenterRow, 2) + math:pow(Col - CenterCol, 2)),
        
        %% Create ring pattern (like digit "0")
        Value = if
            DistanceFromCenter > 6 andalso DistanceFromCenter < 10 ->
                0.8;  %% Bright pixels for the ring
            true ->
                0.1   %% Dark background
        end,
        
        [Value | Acc]
    end, [], lists:seq(0, TotalSize - 1)),
    
    %% Reverse to get correct order and convert to binary
    FinalImageData = lists:reverse(ImageData),
    
    %% Create tensor shape [1, 1, 28, 28]
    #{
        data => FinalImageData,
        shape => [1, 1, ImageSize, ImageSize],
        dtype => float32
    }.

process_mnist_output(Outputs) ->
    %% Process ONNX model outputs to get predicted digit
    %% MNIST models typically output logits for digits 0-9
    
    case Outputs of
        LogitsList when is_list(LogitsList) ->
            %% Direct list of logits - check length
            case length(LogitsList) of
                10 ->
                    {MaxValue, PredictedClass} = find_max_index(LogitsList, 0, 0, -999999),
                    io:format("📊 Confidence: ~.3f for digit ~p~n", [MaxValue, PredictedClass]),
                    PredictedClass;
                N ->
                    io:format("⚠️  Got ~p outputs instead of 10~n", [N]),
                    {MaxValue, PredictedClass} = find_max_index(LogitsList, 0, 0, -999999),
                    io:format("📊 Best guess - Confidence: ~.3f for digit ~p~n", [MaxValue, PredictedClass]),
                    PredictedClass
            end;
        [OutputTensor] when is_map(OutputTensor) ->
            %% Extract logits from output tensor (legacy format)
            case maps:get(data, OutputTensor, undefined) of
                undefined ->
                    io:format("⚠️  No data field in output tensor~n"),
                    unknown;
                LogitsList when is_list(LogitsList) ->
                    {MaxValue, PredictedClass} = find_max_index(LogitsList, 0, 0, -999999),
                    io:format("📊 Confidence: ~.3f for digit ~p~n", [MaxValue, PredictedClass]),
                    PredictedClass;
                Other ->
                    io:format("⚠️  Unexpected output format: ~p~n", [Other]),
                    unknown
            end;
        _ ->
            io:format("⚠️  Unexpected output structure: ~p~n", [Outputs]),
            unknown
    end.

find_max_index([H|T], CurrentIndex, MaxIndex, MaxValue) when H > MaxValue ->
    find_max_index(T, CurrentIndex + 1, CurrentIndex, H);
find_max_index([_H|T], CurrentIndex, MaxIndex, MaxValue) ->
    find_max_index(T, CurrentIndex + 1, MaxIndex, MaxValue);
find_max_index([], _CurrentIndex, MaxIndex, MaxValue) ->
    {MaxValue, MaxIndex}.

