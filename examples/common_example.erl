%% Common examples for both PyTorch and ONNX
-module(common_example).

-export([
    compare_backends/0,
    benchmark_tensors/0,
    model_comparison/2
]).

%% Compare tensor operations between PyTorch and ONNX
compare_backends() ->
    io:format("=== Backend Comparison ===~n"),
    
    Data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    Shape = [2, 3],
    
    % Create tensors with both backends directly
    {ok, TorchTensor} = synapnif:torch_create_tensor_from_list(Data, Shape),
    {ok, ONNXTensor} = synapnif:onnx_create_tensor(Data, Shape, float),
    
    % Compare results
    {ok, TorchData} = synapnif:tensor_data(TorchTensor),
    {ok, ONNXData} = synapnif:onnx_tensor_to_list(ONNXTensor),
    
    io:format("Original data: ~p~n", [Data]),
    io:format("PyTorch result: ~p~n", [TorchData]),
    io:format("ONNX result: ~p~n", [ONNXData]),
    
    % Check if they're the same
    case TorchData =:= ONNXData of
        true -> io:format("✓ Both backends produce identical results~n");
        false -> io:format("✗ Results differ between backends~n")
    end,
    
    % Test tensor shapes
    {ok, TorchShape} = synapnif:tensor_shape(TorchTensor),
    {ok, ONNXShape} = synapnif:onnx_tensor_shape(ONNXTensor),
    
    io:format("PyTorch shape: ~p~n", [TorchShape]),
    io:format("ONNX shape: ~p~n", [ONNXShape]),
    
    case TorchShape =:= ONNXShape of
        true -> io:format("✓ Both backends have identical shapes~n");
        false -> io:format("✗ Shapes differ between backends~n")
    end,
    
    % Test conversion between backends
    io:format("~n=== Backend Conversion Test ===~n"),
    {ok, ConvertedTensor} = synapnif:torch_to_onnx_tensor(TorchTensor),
    {ok, ConvertedData} = synapnif:onnx_tensor_to_list(ConvertedTensor),
    
    io:format("Original PyTorch data: ~p~n", [TorchData]),
    io:format("Converted to ONNX data: ~p~n", [ConvertedData]),
    
    case TorchData =:= ConvertedData of
        true -> io:format("✓ PyTorch to ONNX conversion successful~n");
        false -> io:format("✗ PyTorch to ONNX conversion failed~n")
    end.

%% Benchmark tensor creation and operations
benchmark_tensors() ->
    io:format("=== Tensor Benchmark ===~n"),
    
    Shapes = [[100], [10, 10], [5, 20], [2, 5, 10]],
    
    lists:foreach(fun(Shape) ->
        io:format("Testing shape: ~p~n", [Shape]),
        
        % Generate dummy data for the shape
        Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
        Data = [float(X) || X <- lists:seq(1, Size)],
        
        % Benchmark PyTorch
        TorchTime = timer:tc(fun() ->
            lists:foreach(fun(_) ->
                {ok, _} = synapnif:torch_create_tensor_from_list(Data, Shape)
            end, lists:seq(1, 100))
        end),
        
        % Benchmark ONNX
        ONNXTime = timer:tc(fun() ->
            lists:foreach(fun(_) ->
                {ok, _} = synapnif:onnx_create_tensor(Data, Shape, float)
            end, lists:seq(1, 100))
        end),
        
        io:format("  PyTorch: ~p μs~n", [element(1, TorchTime)]),
        io:format("  ONNX: ~p μs~n", [element(1, ONNXTime)])
    end, Shapes).

%% Compare model loading and prediction between backends
model_comparison(TorchModelPath, ONNXModelPath) ->
    io:format("=== Model Comparison ===~n"),
    
    {ok, TorchSM} = ml_predict_statem:start_link(torch),
    {ok, ONNXSM} = ml_predict_statem:start_link(onnx),
    
    try
        % Load models
        TorchResult = ml_predict_statem:load_model(TorchSM, TorchModelPath),
        ONNXResult = ml_predict_statem:load_model(ONNXSM, ONNXModelPath),
        
        io:format("PyTorch model load: ~p~n", [TorchResult]),
        io:format("ONNX model load: ~p~n", [ONNXResult]),
        
        case {TorchResult, ONNXResult} of
            {ok, ok} ->
                % Both models loaded, try prediction
                InputData = [1.0, 2.0, 3.0, 4.0],
                InputShape = [1, 4],
                
                {ok, TorchInput} = ml_predict_statem:create_tensor_from_data(TorchSM, InputData, InputShape),
                {ok, ONNXInput} = ml_predict_statem:create_tensor_from_data(ONNXSM, InputData, InputShape),
                
                TorchPred = ml_predict_statem:predict(TorchSM, [TorchInput]),
                ONNXPred = ml_predict_statem:predict(ONNXSM, [ONNXInput]),
                
                io:format("PyTorch prediction: ~p~n", [TorchPred]),
                io:format("ONNX prediction: ~p~n", [ONNXPred]);
            _ ->
                io:format("One or both models failed to load~n")
        end
        
    after
        ml_predict_statem:stop(TorchSM),
        ml_predict_statem:stop(ONNXSM)
    end.
