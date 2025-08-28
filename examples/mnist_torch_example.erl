%%%-------------------------------------------------------------------
%%% @doc
%%% MNIST PyTorch Example
%%% 
%%% This module demonstrates MNIST digit classification using PyTorch
%%% tensors and a simple neural network model.
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(mnist_torch_example).

-export([run/0]).

%%%===================================================================
%%% Main Example Function
%%%===================================================================

run() ->
    io:format("=== MNIST PyTorch Classification Example ===~n"),
    
    try
        %% Test PyTorch availability
        {ok, Version} = synap_torch_nif:get_torch_version(),
        io:format("🔧 PyTorch version: ~s~n", [Version]),
        
        %% Run MNIST classification example
        run_mnist_torch_example()
        
    catch
        Class:Reason:Stacktrace ->
            io:format("💥 Exception in MNIST PyTorch example: ~p:~p~n", [Class, Reason]),
            io:format("📊 Stacktrace: ~p~n", [Stacktrace]),
            {error, {exception, Class, Reason}}
    end.

%%%===================================================================
%%% MNIST PyTorch Implementation
%%%===================================================================

run_mnist_torch_example() ->
    io:format("🧠 Starting MNIST digit classification with PyTorch~n"),
    
    try
        %% Create mock MNIST input tensor
        InputTensor = create_mnist_input_tensor(),
        io:format("📊 Created MNIST input tensor: 1x1x28x28~n"),
        
        %% Create a simple neural network weights (mock model)
        {WeightsTensor, BiasesTensor} = create_simple_mnist_model(),
        io:format("🏗️  Created simple neural network model~n"),
        
        %% Run forward pass (prediction)
        PredictionResult = run_forward_pass(InputTensor, WeightsTensor, BiasesTensor),
        
        io:format("✅ MNIST PyTorch example completed successfully!~n"),
        PredictionResult
        
    catch
        Class:Reason:Stacktrace ->
            io:format("💥 Exception during PyTorch inference: ~p:~p~n", [Class, Reason]),
            io:format("📊 Stacktrace: ~p~n", [Stacktrace]),
            {error, {torch_exception, Class, Reason}}
    end.

%%%===================================================================
%%% Tensor Creation and Model Functions
%%%===================================================================

create_mnist_input_tensor() ->
    %% Create a 28x28 MNIST-like input tensor with a pattern
    %% This simulates a digit "7" pattern
    
    ImageSize = 28,
    TotalPixels = ImageSize * ImageSize,
    
    %% Create pattern for digit "7" 
    ImageData = lists:foldl(fun(I, Acc) ->
        Row = I div ImageSize,
        Col = I rem ImageSize,
        
        %% Create "7" pattern: horizontal line at top + diagonal line
        Value = if
            %% Top horizontal line (first 3 rows)
            Row < 3 andalso Col > 5 andalso Col < 23 ->
                0.9;
            %% Diagonal line going down-left 
            Row > 2 andalso abs((23 - Col) - (Row - 3)) < 2 andalso Col > 8 ->
                0.9;
            true ->
                0.1  %% Background
        end,
        
        [Value | Acc]
    end, [], lists:seq(0, TotalPixels - 1)),
    
    FinalImageData = lists:reverse(ImageData),
    
    %% Create PyTorch tensor using synap_torch_nif
    case synap_torch_nif:create_tensor(FinalImageData, [1, 1, ImageSize, ImageSize], float32) of
        {ok, Tensor} ->
            io:format("✅ Input tensor created successfully~n"),
            Tensor;
        {error, Error} ->
            io:format("❌ Failed to create input tensor: ~p~n", [Error]),
            throw({tensor_creation_failed, Error})
    end.

create_simple_mnist_model() ->
    %% Create a simple linear layer for MNIST classification
    %% Input: 784 (28*28) -> Output: 10 (digits 0-9)
    
    InputSize = 28 * 28,
    OutputSize = 10,
    
    %% Create random-ish weights (in real app, these would be trained)
    WeightsData = create_model_weights(InputSize * OutputSize),
    BiasesData = create_model_biases(OutputSize),
    
    %% Create weight tensor [784, 10]
    case synap_torch_nif:create_tensor(WeightsData, [InputSize, OutputSize], float32) of
        {ok, WeightsTensor} ->
            %% Create bias tensor [10]
            case synap_torch_nif:create_tensor(BiasesData, [OutputSize], float32) of
                {ok, BiasesTensor} ->
                    io:format("✅ Model weights and biases created~n"),
                    {WeightsTensor, BiasesTensor};
                {error, BiasError} ->
                    io:format("❌ Failed to create bias tensor: ~p~n", [BiasError]),
                    throw({bias_creation_failed, BiasError})
            end;
        {error, WeightError} ->
            io:format("❌ Failed to create weight tensor: ~p~n", [WeightError]),
            throw({weight_creation_failed, WeightError})
    end.

create_model_weights(NumWeights) ->
    %% Create pseudo-random weights
    %% In a real model, these would be trained parameters
    lists:map(fun(I) ->
        %% Simple pseudo-random based on index
        Seed = (I * 17 + 42) rem 1000,
        (Seed - 500) / 1000.0  %% Range roughly [-0.5, 0.5]
    end, lists:seq(1, NumWeights)).

create_model_biases(NumBiases) ->
    %% Create small bias values
    lists:map(fun(I) ->
        (I - 5) * 0.01  %% Small bias values
    end, lists:seq(1, NumBiases)).

%%%===================================================================
%%% Forward Pass (Inference)
%%%===================================================================

run_forward_pass(InputTensor, WeightsTensor, BiasesTensor) ->
    io:format("🔄 Running forward pass (inference)...~n"),
    
    try
        %% Step 1: Flatten input tensor from [1, 1, 28, 28] to [1, 784]
        case synap_torch_nif:reshape(InputTensor, [1, 784]) of
            {ok, FlattenedInput} ->
                io:format("📊 Input flattened to [1, 784]~n"),
                
                %% Step 2: Matrix multiplication: input @ weights
                case synap_torch_nif:matmul(FlattenedInput, WeightsTensor) of
                    {ok, MatmulResult} ->
                        io:format("✅ Matrix multiplication completed~n"),
                        
                        %% Step 3: Add bias
                        case synap_torch_nif:add(MatmulResult, BiasesTensor) of
                            {ok, LogitsTensor} ->
                                io:format("✅ Bias addition completed~n"),
                                
                                %% Step 4: Apply softmax for probabilities
                                case synap_torch_nif:softmax(LogitsTensor, 1) of
                                    {ok, ProbsTensor} ->
                                        io:format("✅ Softmax applied~n"),
                                        
                                        %% Step 5: Get prediction
                                        process_prediction_result(ProbsTensor);
                                        
                                    {error, SoftmaxError} ->
                                        io:format("❌ Softmax failed: ~p~n", [SoftmaxError]),
                                        {error, softmax_failed}
                                end;
                                
                            {error, AddError} ->
                                io:format("❌ Bias addition failed: ~p~n", [AddError]),
                                {error, bias_add_failed}
                        end;
                        
                    {error, MatmulError} ->
                        io:format("❌ Matrix multiplication failed: ~p~n", [MatmulError]),
                        {error, matmul_failed}
                end;
                
            {error, ReshapeError} ->
                io:format("❌ Reshape failed: ~p~n", [ReshapeError]),
                {error, reshape_failed}
        end
        
    catch
        Class:Reason:Stacktrace ->
            io:format("💥 Exception during forward pass: ~p:~p~n", [Class, Reason]),
            io:format("📊 Stacktrace: ~p~n", [Stacktrace]),
            {error, {forward_pass_exception, Class, Reason}}
    end.

process_prediction_result(ProbsTensor) ->
    %% Extract probabilities and find predicted class
    case synap_torch_nif:tensor_to_list(ProbsTensor) of
        {ok, Probabilities} ->
            io:format("📈 Output probabilities: ~p~n", [Probabilities]),
            
            %% Find the class with highest probability
            {MaxProb, PredictedDigit} = find_max_probability(Probabilities, 0, 0, 0.0),
            
            io:format("🎯 Predicted digit: ~p (confidence: ~.3f)~n", [PredictedDigit, MaxProb]),
            {ok, PredictedDigit, MaxProb};
            
        {error, ConvertError} ->
            io:format("❌ Failed to convert tensor to list: ~p~n", [ConvertError]),
            {error, tensor_conversion_failed}
    end.

find_max_probability([H|T], CurrentIndex, MaxIndex, MaxProb) when H > MaxProb ->
    find_max_probability(T, CurrentIndex + 1, CurrentIndex, H);
find_max_probability([_H|T], CurrentIndex, MaxIndex, MaxProb) ->
    find_max_probability(T, CurrentIndex + 1, MaxIndex, MaxProb);
find_max_probability([], _CurrentIndex, MaxIndex, MaxProb) ->
    {MaxProb, MaxIndex}.
