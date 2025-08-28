-module(tensor_operations).
-export([run/0, compare_backends/0]).

%% Tensor operations example showing both backends
run() ->
    io:format("=== Tensor Operations Example ===~n"),
    
    %% Test PyTorch tensors
    test_torch_tensors(),
    
    %% Test ONNX tensors  
    test_onnx_tensors(),
    
    %% Compare backends
    compare_backends().

test_torch_tensors() ->
    io:format("~n--- PyTorch Tensors ---~n"),
    
    %% Create various tensors
    {ok, T1} = synap_torch_nif:create_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 3], float32),
    {ok, T2} = synap_torch_nif:create_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [2, 3], float32),
    {ok, T3} = synap_torch_nif:create_tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3], float32),
    {ok, T4} = synap_torch_nif:create_tensor([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [2, 3], float32),
    
    %% Show tensor information
    show_tensor_info("Zeros tensor", T1, torch),
    show_tensor_info("Ones tensor", T2, torch),
    show_tensor_info("Random tensor", T3, torch),
    show_tensor_info("Custom tensor", T4, torch).

test_onnx_tensors() ->
    io:format("~n--- ONNX Tensors ---~n"),
    
    %% Create various tensors using ONNX
    {ok, T1} = synap_onnx_nif:create_tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2, 3], float32),
    {ok, T2} = synap_onnx_nif:create_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [2, 3], float32),
    {ok, T3} = synap_onnx_nif:create_tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3], float32),
    {ok, T4} = synap_onnx_nif:create_tensor([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [2, 3], float32),
    
    %% Show tensor information
    show_tensor_info("Zeros tensor", T1, onnx),
    show_tensor_info("Ones tensor", T2, onnx),
    show_tensor_info("Random tensor", T3, onnx),
    show_tensor_info("Custom tensor", T4, onnx).

show_tensor_info(Name, Tensor, Backend) ->
    case Backend of
        torch ->
            {ok, Shape} = synap_torch_nif:tensor_shape(Tensor),
            {ok, Data} = synap_torch_nif:tensor_to_list(Tensor),
            
            io:format("~s:~n", [Name]),
            io:format("  Shape: ~p~n", [Shape]),
            io:format("  Data Type: float32~n"),
            io:format("  Data: ~p~n", [Data]);
        onnx ->
            {ok, Shape} = synap_onnx_nif:tensor_shape(Tensor),
            {ok, Data} = synap_onnx_nif:tensor_to_list(Tensor),
            
            io:format("~s:~n", [Name]),
            io:format("  Shape: ~p~n", [Shape]),
            io:format("  Data Type: float32~n"),
            io:format("  Data: ~p~n", [Data])
    end.

compare_backends() ->
    io:format("~n--- Backend Comparison ---~n"),
    
    %% Create identical tensors in both backends
    Data = [1.0, 2.0, 3.0, 4.0],
    Shape = [2, 2],
    
    {ok, TorchTensor} = synap_torch_nif:create_tensor(Data, Shape, float32),
    {ok, ONNXTensor} = synap_onnx_nif:create_tensor(Data, Shape, float32),
    
    io:format("Created identical tensors in both backends~n"),
    
    %% Compare data
    {ok, TorchData} = synap_torch_nif:tensor_to_list(TorchTensor),
    {ok, ONNXData} = synap_onnx_nif:tensor_to_list(ONNXTensor),
    
    io:format("PyTorch data: ~p~n", [TorchData]),
    io:format("ONNX data: ~p~n", [ONNXData]),
    
    case TorchData =:= ONNXData of
        true -> io:format("✓ Data matches between backends~n");
        false -> io:format("✗ Data differs between backends~n")
    end,
    
    %% Compare shapes
    {ok, TorchShape} = synap_torch_nif:tensor_shape(TorchTensor),
    {ok, ONNXShape} = synap_onnx_nif:tensor_shape(ONNXTensor),
    
    case TorchShape =:= ONNXShape of
        true -> io:format("✓ Shapes match between backends~n");
        false -> io:format("✗ Shapes differ between backends~n")
    end,
    
    io:format("~n--- Tensor Operations ---~n"),
    
    %% Test basic operations (PyTorch only for now)
    {ok, T1} = synap_torch_nif:create_tensor([1.0, 2.0], [2, 1], float32),
    {ok, T2} = synap_torch_nif:create_tensor([3.0, 4.0], [2, 1], float32),
    
    case synap_torch_nif:add(T1, T2) of
        {ok, AddResult} ->
            {ok, AddData} = synap_torch_nif:tensor_to_list(AddResult),
            io:format("Addition [1,2] + [3,4] = ~p~n", [AddData]);
        {error, AddReason} ->
            io:format("Addition failed: ~p~n", [AddReason])
    end,
    
    %% Test reshaping (PyTorch only for now)
    {ok, OriginalTensor} = synap_torch_nif:create_tensor([1.0, 2.0, 3.0, 4.0], [4], float32),
    case synap_torch_nif:reshape(OriginalTensor, [2, 2]) of
        {ok, ReshapedTensor} ->
            {ok, ReshapedData} = synap_torch_nif:tensor_to_list(ReshapedTensor),
            {ok, ReshapedShape} = synap_torch_nif:tensor_shape(ReshapedTensor),
            io:format("Reshaped [4] -> [2,2]: ~p (shape: ~p)~n", [ReshapedData, ReshapedShape]);
        {error, ReshapeReason} ->
            io:format("Reshape failed: ~p~n", [ReshapeReason])
    end,
    
    %% Test tensor conversions
    io:format("~n--- Tensor Conversions ---~n"),
    
    %% Convert PyTorch tensor to ONNX tensor
    case synapnif:torch_to_onnx_tensor(TorchTensor) of
        {ok, ConvertedONNXTensor} ->
            {ok, ConvertedData} = synapnif:onnx_tensor_to_list(ConvertedONNXTensor),
            io:format("PyTorch -> ONNX conversion: ~p~n", [ConvertedData]);
        {error, ConvertReason} ->
            io:format("PyTorch -> ONNX conversion failed: ~p~n", [ConvertReason])
    end,
    
    %% Convert ONNX tensor to PyTorch tensor
    case synapnif:onnx_to_torch_tensor(ONNXTensor) of
        {ok, ConvertedTorchTensor} ->
            {ok, ConvertedData2} = synap_torch_nif:tensor_to_list(ConvertedTorchTensor),
            io:format("ONNX -> PyTorch conversion: ~p~n", [ConvertedData2]);
        {error, ConvertReason2} ->
            io:format("ONNX -> PyTorch conversion failed: ~p~n", [ConvertReason2])
    end.
