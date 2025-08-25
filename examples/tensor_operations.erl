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
    {ok, T1} = torch_tensor:zeros([2, 3]),
    {ok, T2} = torch_tensor:ones([2, 3]),
    {ok, T3} = torch_tensor:rand([2, 3]),
    {ok, T4} = torch_tensor:from_list([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [2, 3]),
    
    %% Show tensor information
    show_tensor_info("Zeros tensor", T1, torch),
    show_tensor_info("Ones tensor", T2, torch),
    show_tensor_info("Random tensor", T3, torch),
    show_tensor_info("Custom tensor", T4, torch).

test_onnx_tensors() ->
    io:format("~n--- ONNX Tensors ---~n"),
    
    %% Create various tensors
    {ok, T1} = onnx_tensor:zeros([2, 3]),
    {ok, T2} = onnx_tensor:ones([2, 3]),
    {ok, T3} = onnx_tensor:rand([2, 3]),
    {ok, T4} = onnx_tensor:from_list([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [2, 3]),
    
    %% Show tensor information
    show_tensor_info("Zeros tensor", T1, onnx),
    show_tensor_info("Ones tensor", T2, onnx),
    show_tensor_info("Random tensor", T3, onnx),
    show_tensor_info("Custom tensor", T4, onnx).

show_tensor_info(Name, Tensor, Backend) ->
    Module = case Backend of
        torch -> torch_tensor;
        onnx -> onnx_tensor
    end,
    
    {ok, Shape} = Module:shape(Tensor),
    {ok, Size} = Module:size(Tensor),
    {ok, DataType} = Module:dtype(Tensor),
    {ok, Data} = Module:to_list(Tensor),
    
    io:format("~s:~n", [Name]),
    io:format("  Shape: ~p~n", [Shape]),
    io:format("  Size: ~p~n", [Size]),
    io:format("  Data Type: ~p~n", [DataType]),
    io:format("  Data: ~p~n", [Data]).

compare_backends() ->
    io:format("~n--- Backend Comparison ---~n"),
    
    %% Create identical tensors in both backends
    Data = [1.0, 2.0, 3.0, 4.0],
    Shape = [2, 2],
    
    {ok, TorchTensor} = torch_tensor:from_list(Data, Shape),
    {ok, ONNXTensor} = onnx_tensor:from_list(Data, Shape),
    
    io:format("Created identical tensors in both backends~n"),
    
    %% Compare data
    {ok, TorchData} = torch_tensor:to_list(TorchTensor),
    {ok, ONNXData} = onnx_tensor:to_list(ONNXTensor),
    
    io:format("PyTorch data: ~p~n", [TorchData]),
    io:format("ONNX data: ~p~n", [ONNXData]),
    
    case TorchData =:= ONNXData of
        true -> io:format("✓ Data matches between backends~n");
        false -> io:format("✗ Data differs between backends~n")
    end,
    
    %% Compare shapes
    {ok, TorchShape} = torch_tensor:shape(TorchTensor),
    {ok, ONNXShape} = onnx_tensor:shape(ONNXTensor),
    
    case TorchShape =:= ONNXShape of
        true -> io:format("✓ Shapes match between backends~n");
        false -> io:format("✗ Shapes differ between backends~n")
    end.
