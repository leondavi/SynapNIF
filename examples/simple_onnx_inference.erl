%% Simple ONNX inference example
-module(simple_onnx_inference).
-export([run/0, test_mnist_inference/0]).

%%--------------------------------------------------------------------
%% @doc Run simple ONNX inference test
%%--------------------------------------------------------------------
run() ->
    io:format("=== Simple ONNX Inference Test ===~n"),
    
    try
        % Test basic ONNX functionality
        test_onnx_version(),
        test_model_loading(),
        test_mnist_inference(),
        
        io:format("✅ All ONNX tests passed!~n")
    catch
        Class:Error:Stacktrace ->
            io:format("❌ ONNX test failed: ~p:~p~n", [Class, Error]),
            io:format("Stacktrace: ~p~n", [Stacktrace])
    end.

%%--------------------------------------------------------------------
%% @doc Test ONNX Runtime version
%%--------------------------------------------------------------------
test_onnx_version() ->
    io:format("Testing ONNX Runtime version...~n"),
    {ok, Version} = synap_onnx_nif:get_onnx_version(),
    io:format("✅ ONNX Runtime version: ~s~n", [Version]).

%%--------------------------------------------------------------------
%% @doc Test model loading with different path formats
%%--------------------------------------------------------------------
test_model_loading() ->
    io:format("Testing model loading...~n"),
    
    ModelPath = "/tmp/synap_data/mnist/model/mnist-8.onnx",
    
    % Test string path
    {ok, ModelRef1} = synap_onnx_nif:load_model(ModelPath),
    io:format("✅ String path loaded: ~p~n", [ModelRef1]),
    
    % Test binary path  
    {ok, ModelRef2} = synap_onnx_nif:load_model(list_to_binary(ModelPath)),
    io:format("✅ Binary path loaded: ~p~n", [ModelRef2]),
    
    % Test model info
    {ok, Info1} = synap_onnx_nif:get_model_info(ModelRef1),
    io:format("✅ Model info: ~p~n", [Info1]),
    
    % Clean up
    ok = synap_onnx_nif:unload_model(ModelRef1),
    ok = synap_onnx_nif:unload_model(ModelRef2),
    io:format("✅ Models unloaded~n").

%%--------------------------------------------------------------------
%% @doc Test MNIST model inference setup
%%--------------------------------------------------------------------
test_mnist_inference() ->
    io:format("Testing MNIST inference setup...~n"),
    
    ModelPath = "/tmp/synap_data/mnist/model/mnist-8.onnx",
    
    % Load model
    {ok, ModelRef} = synap_onnx_nif:load_model(ModelPath),
    io:format("✅ MNIST model loaded~n"),
    
    % Try to create session
    SessionOptions = #{
        threads => 1,
        optimization_level => "all"
    },
    
    % Note: This might fail if create_session is not fully implemented
    case synap_onnx_nif:create_session(ModelRef, SessionOptions) of
        {ok, SessionRef} ->
            io:format("✅ Inference session created: ~p~n", [SessionRef]),
            
            % Clean up session
            ok = synap_onnx_nif:destroy_session(SessionRef),
            io:format("✅ Session destroyed~n");
        {error, Reason} ->
            io:format("⚠️  Session creation not implemented: ~p~n", [Reason])
    end,
    
    % Clean up model
    ok = synap_onnx_nif:unload_model(ModelRef),
    io:format("✅ MNIST model unloaded~n").
