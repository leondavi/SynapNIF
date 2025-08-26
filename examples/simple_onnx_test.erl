-module(simple_onnx_test).
-export([run/0]).

run() ->
    io:format("=== Simple ONNX Runtime Test ===~n"),
    
    % Test ONNX Runtime basic functionality
    test_onnx_runtime(),
    
    % Test MNIST model loading
    test_mnist_model(),
    
    io:format("=== ONNX tests completed ===~n").

test_onnx_runtime() ->
    io:format("Testing ONNX Runtime basic functionality...~n"),
    
    % Test basic ONNX functionality
    {ok, TestResult} = synap_onnx_nif:test_onnx(),
    io:format("ONNX test: ~s~n", [TestResult]),
    
    % Get ONNX version
    {ok, Version} = synap_onnx_nif:get_onnx_version(),
    io:format("ONNX Runtime version: ~s~n", [Version]).

test_mnist_model() ->
    io:format("Testing MNIST model loading...~n"),
    
    ModelPath = <<"/tmp/synap_data/mnist/model/mnist-8.onnx">>,
    
    % Check if model file exists
    case file:read_file_info(binary_to_list(ModelPath)) of
        {ok, _FileInfo} ->
            io:format("Model file found, attempting to load...~n"),
            
            % Load the model
            case synap_onnx_nif:load_model(ModelPath) of
                {ok, ModelRef} ->
                    io:format("MNIST model loaded successfully!~n"),
                    io:format("Model reference: ~p~n", [ModelRef]),
                    
                    % Get model info if available
                    case synap_onnx_nif:get_model_info(ModelRef) of
                        {ok, Info} ->
                            io:format("Model info: ~p~n", [Info]);
                        {error, Reason} ->
                            io:format("Could not get model info: ~p~n", [Reason])
                    end;
                {error, Reason} ->
                    io:format("Failed to load model: ~p~n", [Reason])
            end;
        {error, enoent} ->
            io:format("MNIST model not found. Please run: ./scripts/download_mnist_data.sh~n")
    end.
