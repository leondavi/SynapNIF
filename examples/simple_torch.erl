-module(simple_torch).
-export([run/0]).

%% Simple PyTorch example
run() ->
    logger:info("=== Simple PyTorch Example ==="),
    
    %% Create a PyTorch model state machine
    {ok, StateMachine} = ml_predict_statem:start_link(torch),
    logger:info("Created PyTorch model state machine"),
    
    %% Create some test tensors
    {ok, Tensor1} = torch_tensor:from_list([1.0, 2.0, 3.0, 4.0], [2, 2]),
    logger:info("Created tensor with shape [2, 2]"),
    
    %% Get tensor information
    {ok, Shape} = torch_tensor:shape(Tensor1),
    {ok, DataType} = torch_tensor:dtype(Tensor1),
    {ok, Data} = torch_tensor:to_list(Tensor1),
    
    logger:info("Tensor shape: ~p", [Shape]),
    logger:info("Tensor dtype: ~p", [DataType]),
    logger:info("Tensor data: ~p", [Data]),
    
    %% Create different types of tensors
    {ok, ZeroTensor} = torch_tensor:zeros([3, 3]),
    {ok, OneTensor} = torch_tensor:ones([2, 3]),
    {ok, RandTensor} = torch_tensor:rand([2, 2]),
    
    logger:info("Created zero tensor [3, 3]"),
    logger:info("Created ones tensor [2, 3]"),
    logger:info("Created random tensor [2, 2]"),
    
    %% Show random tensor data
    {ok, RandData} = torch_tensor:to_list(RandTensor),
    logger:info("Random tensor data: ~p", [RandData]),
    
    %% Get model info (should show not loaded)
    Info = ml_predict_statem:get_model_info(StateMachine),
    logger:info("Model info: ~p", [Info]),
    
    %% Note: To actually load and run a model, you would need a .pt file:
    %% ok = ml_predict_statem:load_model(StateMachine, "path/to/your/model.pt"),
    %% {ok, Outputs} = ml_predict_statem:predict(StateMachine, [Tensor1]),
    
    %% Clean up
    ml_predict_statem:stop(StateMachine),
    logger:info("PyTorch example completed successfully!").
