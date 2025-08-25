-module(simple_torch).
-export([run/0]).

%% Simple PyTorch example
run() ->
    io:format("=== Simple PyTorch Example ===~n"),
    
    %% Create a PyTorch model state machine
    {ok, StateMachine} = ml_predict_statem:start_link(torch),
    io:format("Created PyTorch model state machine~n"),
    
    %% Create some test tensors
    {ok, Tensor1} = torch_tensor:from_list([1.0, 2.0, 3.0, 4.0], [2, 2]),
    io:format("Created tensor with shape [2, 2]~n"),
    
    %% Get tensor information
    {ok, Shape} = torch_tensor:shape(Tensor1),
    {ok, DataType} = torch_tensor:dtype(Tensor1),
    {ok, Data} = torch_tensor:to_list(Tensor1),
    
    io:format("Tensor shape: ~p~n", [Shape]),
    io:format("Tensor dtype: ~p~n", [DataType]),
    io:format("Tensor data: ~p~n", [Data]),
    
    %% Create different types of tensors
    {ok, ZeroTensor} = torch_tensor:zeros([3, 3]),
    {ok, OneTensor} = torch_tensor:ones([2, 3]),
    {ok, RandTensor} = torch_tensor:rand([2, 2]),
    
    io:format("Created zero tensor [3, 3]~n"),
    io:format("Created ones tensor [2, 3]~n"),
    io:format("Created random tensor [2, 2]~n"),
    
    %% Show random tensor data
    {ok, RandData} = torch_tensor:to_list(RandTensor),
    io:format("Random tensor data: ~p~n", [RandData]),
    
    %% Get model info (should show not loaded)
    Info = ml_predict_statem:get_model_info(StateMachine),
    io:format("Model info: ~p~n", [Info]),
    
    %% Note: To actually load and run a model, you would need a .pt file:
    %% ok = ml_predict_statem:load_model(StateMachine, "path/to/your/model.pt"),
    %% {ok, Outputs} = ml_predict_statem:predict(StateMachine, [Tensor1]),
    
    %% Clean up
    ml_predict_statem:stop(StateMachine),
    io:format("PyTorch example completed successfully!~n").
