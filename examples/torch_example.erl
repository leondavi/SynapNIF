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
    {ok, Tensor1} = synap_torch_nif:create_tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3], float32),
    {ok, Shape1} = synap_torch_nif:tensor_shape(Tensor1),
    {ok, Data1} = synap_torch_nif:tensor_to_list(Tensor1),
    io:format("Random tensor shape: ~p~n", [Shape1]),
    io:format("Random tensor data: ~p~n", [Data1]),
    
    % Create a tensor from specific data
    Data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    Shape = [2, 3],
    {ok, Tensor2} = synap_torch_nif:create_tensor(Data, Shape, float32),
    {ok, Data2} = synap_torch_nif:tensor_to_list(Tensor2),
    io:format("Created tensor data: ~p~n", [Data2]),
    
    % Create zeros and ones tensors
    {ok, Zeros} = synap_torch_nif:create_tensor([0.0, 0.0, 0.0, 0.0], [2, 2], float32),
    {ok, ZerosData} = synap_torch_nif:tensor_to_list(Zeros),
    io:format("Zeros tensor: ~p~n", [ZerosData]),
    
    {ok, Ones} = synap_torch_nif:create_tensor([1.0, 1.0, 1.0, 1.0], [2, 2], float32),
    {ok, OnesData} = synap_torch_nif:tensor_to_list(Ones),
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
                            {ok, OutputData} = synap_torch_nif:tensor_to_list(OutputTensor),
                            {ok, OutputShape} = synap_torch_nif:tensor_shape(OutputTensor),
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
    
    % Test different tensor shapes using direct NIF calls
    Shapes = [[3], [2, 3], [2, 3, 4], [1, 28, 28]],
    
    lists:foreach(fun(Shape) ->
        {ok, Tensor} = synapnif:create_zeros_tensor(Shape),
        {ok, TensorShape} = synap_torch_nif:tensor_shape(Tensor),
        io:format("Created tensor with shape: ~p~n", [TensorShape])
    end, Shapes),
    
    % Test with actual data
    Data = lists:seq(1, 12),
    FloatData = [float(X) || X <- Data],
    {ok, Tensor} = synapnif:torch_create_tensor_from_list(FloatData, [3, 4]),
    {ok, RetrievedData} = synap_torch_nif:tensor_to_list(Tensor),
    io:format("Original: ~p~n", [FloatData]),
    io:format("Retrieved: ~p~n", [RetrievedData]),
    
    % Test tensor operations
    {ok, T1} = synap_torch_nif:create_tensor([1.0, 2.0], [2, 1], float32),
    {ok, T2} = synap_torch_nif:create_tensor([3.0, 4.0], [2, 1], float32),
    
    case synap_torch_nif:add(T1, T2) of
        {ok, AddResult} ->
            {ok, AddData} = synap_torch_nif:tensor_to_list(AddResult),
            io:format("Addition result: ~p~n", [AddData]);
        {error, AddReason} ->
            io:format("Addition failed: ~p~n", [AddReason])
    end,
    
    ok.
