%%%-------------------------------------------------------------------
%%% @doc
%%% SynapNIF Practical Example
%%% 
%%% This module demonstrates a practical machine learning workflow
%%% using both PyTorch and ONNX Runtime backends within the same
%%% Erlang application. This shows how they can work together for
%%% different parts of an ML pipeline.
%%%
%%% Use case: Feature extraction with PyTorch, inference with ONNX
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(practical_example).

-export([
    run_ml_pipeline/0,
    feature_extraction_example/0,
    model_inference_example/0
]).

%% @doc Run a complete ML pipeline using both backends
run_ml_pipeline() ->
    io:format("🚀 Running practical ML pipeline with SynapNIF~n"),
    
    %% Step 1: Feature extraction using PyTorch
    Features = extract_features_with_pytorch(),
    
    %% Step 2: Model inference using ONNX (simulated)
    Results = inference_with_onnx(Features),
    
    %% Step 3: Post-processing
    ProcessedResults = post_process_results(Results),
    
    io:format("📊 Pipeline Results: ~p~n", [ProcessedResults]),
    io:format("✅ ML Pipeline completed successfully!~n").

%% @doc Feature extraction using PyTorch tensors
extract_features_with_pytorch() ->
    io:format("🔧 Extracting features using PyTorch...~n"),
    
    %% Create sample input tensors
    {ok, InputTensor1} = synap_torch_nif:create_tensor([1, 3, 224, 224], float32),
    {ok, InputTensor2} = synap_torch_nif:create_tensor([1, 3, 224, 224], float32),
    
    %% Simulate feature extraction (in real scenario, these would be
    %% actual neural network forward passes)
    Features = [
        {image_1, InputTensor1},
        {image_2, InputTensor2}
    ],
    
    io:format("  ✅ Extracted ~p features~n", [length(Features)]),
    Features.

%% @doc Model inference using ONNX Runtime
inference_with_onnx(_Features) ->
    io:format("🧠 Running inference using ONNX Runtime...~n"),
    
    %% Get ONNX version to verify backend is working
    {ok, Version} = synap_onnx_nif:get_onnx_version(),
    io:format("  📋 Using ONNX Runtime version: ~s~n", [Version]),
    
    %% In a real scenario, we would:
    %% 1. Load an ONNX model
    %% 2. Create an inference session
    %% 3. Run inference on the features
    %% 4. Get predictions
    
    %% For now, simulate results
    SimulatedResults = [
        {classification, <<"cat">>, 0.85},
        {classification, <<"dog">>, 0.92}
    ],
    
    io:format("  ✅ Generated ~p predictions~n", [length(SimulatedResults)]),
    SimulatedResults.

%% @doc Post-process inference results
post_process_results(Results) ->
    io:format("📈 Post-processing results...~n"),
    
    %% Extract confidence scores and apply threshold
    Threshold = 0.8,
    FilteredResults = lists:filter(fun({_, _, Confidence}) -> 
        Confidence >= Threshold 
    end, Results),
    
    io:format("  ✅ Filtered ~p high-confidence results~n", [length(FilteredResults)]),
    FilteredResults.

%% @doc Standalone PyTorch feature extraction example
feature_extraction_example() ->
    io:format("🔧 PyTorch Feature Extraction Example~n"),
    
    %% Check PyTorch version
    {ok, Version} = synap_torch_nif:get_torch_version(),
    io:format("📋 PyTorch version: ~s~n", [Version]),
    
    %% Create different tensor types for various feature extraction tasks
    TensorConfigs = [
        {image_features, [1, 3, 224, 224]},
        {text_embeddings, [1, 512]},
        {audio_features, [1, 80, 300]},
        {tabular_features, [1, 128]}
    ],
    
    %% Create tensors for each feature type
    lists:foreach(fun({Name, Shape}) ->
        {ok, Tensor} = synap_torch_nif:create_tensor(Shape, float32),
        io:format("  ✅ Created ~s tensor: ~p~n", [Name, Tensor])
    end, TensorConfigs),
    
    io:format("✅ Feature extraction example completed~n").

%% @doc Standalone ONNX model inference example
model_inference_example() ->
    io:format("🧠 ONNX Model Inference Example~n"),
    
    %% Check ONNX Runtime version
    {ok, Version} = synap_onnx_nif:get_onnx_version(),
    io:format("📋 ONNX Runtime version: ~s~n", [Version]),
    
    %% Simulate different model types that could be loaded
    ModelTypes = [
        {image_classifier, <<"ResNet50 for image classification">>},
        {nlp_model, <<"BERT for text analysis">>},
        {recommender, <<"Collaborative filtering model">>},
        {time_series, <<"LSTM for forecasting">>}
    ],
    
    %% Display model capabilities
    lists:foreach(fun({ModelType, Description}) ->
        io:format("  📋 ~s: ~s~n", [ModelType, Description])
    end, ModelTypes),
    
    io:format("✅ Model inference example completed~n").
