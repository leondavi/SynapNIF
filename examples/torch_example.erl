%% Example usage of SynapNIF with PyTorch
-module(torch_example).

-export([
    simple_tensor_example/0,
    model_prediction_example/1,
    tensor_operations_example/0
]).

%% Simple tensor creation and manipulation example
simple_tensor_example() ->
    io:format("=== PyTorch Tensor Example ===~n"),
    
    % Create a simple 2x3 tensor with random values
    {ok, Tensor1} = torch_tensor:rand([2, 3]),
    {ok, Shape1} = torch_tensor:shape(Tensor1),
    {ok, Data1} = torch_tensor:to_list(Tensor1),
    io:format("Random tensor shape: ~p~n", [Shape1]),
    io:format("Random tensor data: ~p~n", [Data1]),
    
    % Create a tensor from specific data
    Data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    Shape = [2, 3],
    {ok, Tensor2} = torch_tensor:from_list(Data, Shape),
    {ok, Data2} = torch_tensor:to_list(Tensor2),
    io:format("Created tensor data: ~p~n", [Data2]),
    
    % Create zeros and ones tensors
    {ok, Zeros} = torch_tensor:zeros([2, 2]),
    {ok, ZerosData} = torch_tensor:to_list(Zeros),
    io:format("Zeros tensor: ~p~n", [ZerosData]),
    
    {ok, Ones} = torch_tensor:ones([2, 2]),
    {ok, OnesData} = torch_tensor:to_list(Ones),
    io:format("Ones tensor: ~p~n", [OnesData]),
    
    ok.

%% Example of using the state machine with a PyTorch model
model_prediction_example(ModelPath) ->
    io:format("=== PyTorch Model Prediction Example ===~n"),
    
    % Start the ML prediction state machine with PyTorch backend
    {ok, StateMachine} = ml_predict_statem:start_link(torch),
    
    try
        % Load the model
        case ml_predict_statem:load_model(StateMachine, ModelPath) of
            ok ->
                io:format("Model loaded successfully~n"),
                
                % Create some input tensors
                InputData = [1.0, 2.0, 3.0, 4.0],
                InputShape = [1, 4], % Batch size 1, 4 features
                {ok, InputTensor} = ml_predict_statem:create_tensor_from_data(StateMachine, InputData, InputShape),
                
                % Run prediction
                case ml_predict_statem:predict(StateMachine, [InputTensor]) of
                    {ok, Outputs} ->
                        io:format("Prediction successful, outputs: ~p~n", [length(Outputs)]),
                        
                        % Print output data
                        lists:foreach(fun(OutputTensor) ->
                            {ok, OutputData} = torch_tensor:to_list(OutputTensor),
                            {ok, OutputShape} = torch_tensor:shape(OutputTensor),
                            io:format("Output shape: ~p, data: ~p~n", [OutputShape, OutputData])
                        end, Outputs);
                    {error, Reason} ->
                        io:format("Prediction failed: ~p~n", [Reason])
                end;
            {error, Reason} ->
                io:format("Failed to load model: ~p~n", [Reason])
        end
    after
        ml_predict_statem:stop(StateMachine)
    end.

%% Example of various tensor operations
tensor_operations_example() ->
    io:format("=== PyTorch Tensor Operations Example ===~n"),
    
    % Create a prediction state machine for tensor operations
    {ok, StateMachine} = ml_predict_statem:start_link(torch),
    
    try
        % Test different tensor shapes
        Shapes = [[3], [2, 3], [2, 3, 4], [1, 28, 28]],
        
        lists:foreach(fun(Shape) ->
            {ok, Tensor} = ml_predict_statem:create_tensor(StateMachine, Shape),
            {ok, TensorShape} = torch_tensor:shape(Tensor),
            {ok, TensorSize} = torch_tensor:size(Tensor),
            {ok, DataType} = torch_tensor:dtype(Tensor),
            io:format("Shape: ~p, Size: ~p, Type: ~p~n", [TensorShape, TensorSize, DataType])
        end, Shapes),
        
        % Test with different data types (when implemented)
        Data = lists:seq(1, 12),
        FloatData = [float(X) || X <- Data],
        {ok, Tensor} = ml_predict_statem:create_tensor_from_data(StateMachine, FloatData, [3, 4]),
        {ok, RetrievedData} = torch_tensor:to_list(Tensor),
        io:format("Original: ~p~n", [FloatData]),
        io:format("Retrieved: ~p~n", [RetrievedData])
        
    after
        ml_predict_statem:stop(StateMachine)
    end.
