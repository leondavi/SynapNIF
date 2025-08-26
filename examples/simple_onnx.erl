-module(simple_onnx).
-export([run/0]).

%% Simple ONNX example
run() ->
    logger:info("=== Simple ONNX Example ==="),
    
    %% Create an ONNX model state machine
    {ok, StateMachine} = ml_predict_statem:start_link(onnx),
    logger:info("Created ONNX model state machine"),
    
    %% Create some test tensors
    {ok, Tensor1} = onnx_tensor:from_list([1.0, 2.0, 3.0, 4.0], [2, 2]),
    logger:info("Created tensor with shape [2, 2]"),
    
    %% Get tensor information
    {ok, Shape} = onnx_tensor:shape(Tensor1),
    {ok, DataType} = onnx_tensor:dtype(Tensor1),
    {ok, Data} = onnx_tensor:to_list(Tensor1),
    
    logger:info("Tensor shape: ~p", [Shape]),
    logger:info("Tensor dtype: ~p", [DataType]),
    logger:info("Tensor data: ~p", [Data]),
    
    %% Create different types of tensors
    {ok, ZeroTensor} = onnx_tensor:zeros([3, 3]),
    {ok, OneTensor} = onnx_tensor:ones([2, 3]),
    {ok, RandTensor} = onnx_tensor:rand([2, 2]),
    
    logger:info("Created zero tensor [3, 3]"),
    logger:info("Created ones tensor [2, 3]"),
    logger:info("Created random tensor [2, 2]"),
    
    %% Show random tensor data
    {ok, RandData} = onnx_tensor:to_list(RandTensor),
    logger:info("Random tensor data: ~p", [RandData]),
    
    %% Get model info (should show not loaded)
    Info = ml_predict_statem:get_model_info(StateMachine),
    logger:info("Model info: ~p", [Info]),
    
    %% Note: To actually load and run a model, you would need an .onnx file:
    %% ok = ml_predict_statem:load_model(StateMachine, "path/to/your/model.onnx"),
    %% {ok, Outputs} = ml_predict_statem:predict(StateMachine, [Tensor1]),
    
    %% Clean up
    ml_predict_statem:stop(StateMachine),
    logger:info("ONNX example completed successfully!").
