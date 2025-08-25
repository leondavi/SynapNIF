-module(simple_onnx).
-export([run/0]).

%% Simple ONNX example
run() ->
    io:format("=== Simple ONNX Example ===~n"),
    
    %% Create an ONNX model state machine
    {ok, StateMachine} = ml_predict_statem:start_link(onnx),
    io:format("Created ONNX model state machine~n"),
    
    %% Create some test tensors
    {ok, Tensor1} = onnx_tensor:from_list([1.0, 2.0, 3.0, 4.0], [2, 2]),
    io:format("Created tensor with shape [2, 2]~n"),
    
    %% Get tensor information
    {ok, Shape} = onnx_tensor:shape(Tensor1),
    {ok, DataType} = onnx_tensor:dtype(Tensor1),
    {ok, Data} = onnx_tensor:to_list(Tensor1),
    
    io:format("Tensor shape: ~p~n", [Shape]),
    io:format("Tensor dtype: ~p~n", [DataType]),
    io:format("Tensor data: ~p~n", [Data]),
    
    %% Create different types of tensors
    {ok, ZeroTensor} = onnx_tensor:zeros([3, 3]),
    {ok, OneTensor} = onnx_tensor:ones([2, 3]),
    {ok, RandTensor} = onnx_tensor:rand([2, 2]),
    
    io:format("Created zero tensor [3, 3]~n"),
    io:format("Created ones tensor [2, 3]~n"),
    io:format("Created random tensor [2, 2]~n"),
    
    %% Show random tensor data
    {ok, RandData} = onnx_tensor:to_list(RandTensor),
    io:format("Random tensor data: ~p~n", [RandData]),
    
    %% Get model info (should show not loaded)
    Info = ml_predict_statem:get_model_info(StateMachine),
    io:format("Model info: ~p~n", [Info]),
    
    %% Note: To actually load and run a model, you would need an .onnx file:
    %% ok = ml_predict_statem:load_model(StateMachine, "path/to/your/model.onnx"),
    %% {ok, Outputs} = ml_predict_statem:predict(StateMachine, [Tensor1]),
    
    %% Clean up
    ml_predict_statem:stop(StateMachine),
    io:format("ONNX example completed successfully!~n").
