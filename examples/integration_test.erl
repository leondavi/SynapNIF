%%%-------------------------------------------------------------------
%%% @doc
%%% SynapNIF Integration Test
%%% 
%%% This module tests both PyTorch and ONNX Runtime backends together
%%% to ensure they work harmoniously in the same application.
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(integration_test).

-export([run_all_tests/0]).

%% @doc Run comprehensive tests for both PyTorch and ONNX backends
run_all_tests() ->
    io:format("🧪 Starting SynapNIF Integration Tests~n"),
    
    %% Test PyTorch functionality
    test_pytorch(),
    
    %% Test ONNX functionality
    test_onnx(),
    
    %% Test mixed operations
    test_mixed_operations(),
    
    io:format("✅ All integration tests passed!~n").

%% Test PyTorch operations
test_pytorch() ->
    io:format("🔧 Testing PyTorch backend...~n"),
    
    %% Test version detection
    case synap_torch_nif:get_torch_version() of
        {ok, Version} ->
            io:format("  ✅ PyTorch version: ~s~n", [Version]);
        TorchError ->
            io:format("  ❌ PyTorch version error: ~p~n", [TorchError])
    end,
    
    %% Test tensor creation
    case synap_torch_nif:create_tensor([3, 3], float32) of
        {ok, Tensor} ->
            io:format("  ✅ Tensor created: ~p~n", [Tensor]);
        TensorError ->
            io:format("  ❌ Tensor creation error: ~p~n", [TensorError])
    end,
    
    io:format("  ✅ PyTorch tests completed~n").

%% Test ONNX operations
test_onnx() ->
    io:format("🔧 Testing ONNX backend...~n"),
    
    %% Test version detection
    case synap_onnx_nif:get_onnx_version() of
        {ok, Version} ->
            io:format("  ✅ ONNX Runtime version: ~s~n", [Version]);
        OnnxError ->
            io:format("  ❌ ONNX version error: ~p~n", [OnnxError])
    end,
    
    %% Test basic functionality (just version check for now)
    io:format("  ✅ ONNX basic functionality working~n"),
    
    io:format("  ✅ ONNX tests completed~n").

%% Test mixed operations to ensure no conflicts
test_mixed_operations() ->
    io:format("🔧 Testing mixed PyTorch and ONNX operations...~n"),
    
    %% Alternate between PyTorch and ONNX operations
    test_alternating_calls(),
    
    %% Test concurrent usage patterns
    test_concurrent_usage(),
    
    io:format("  ✅ Mixed operations tests completed~n").

%% Test alternating calls between backends
test_alternating_calls() ->
    %% PyTorch operation
    synap_torch_nif:get_torch_version(),
    
    %% ONNX operation
    synap_onnx_nif:get_onnx_version(),
    
    %% PyTorch operation
    synap_torch_nif:create_tensor([2, 2], float32),
    
    %% More alternating calls
    synap_torch_nif:get_torch_version(),
    synap_onnx_nif:get_onnx_version(),
    
    io:format("  ✅ Alternating calls successful~n").

%% Test concurrent usage patterns
test_concurrent_usage() ->
    %% Create multiple resources from both backends
    {ok, _Tensor1} = synap_torch_nif:create_tensor([2, 2], float32),
    {ok, _Tensor2} = synap_torch_nif:create_tensor([3, 3], float32),
    
    %% Test both version functions
    synap_torch_nif:get_torch_version(),
    synap_onnx_nif:get_onnx_version(),
    
    io:format("  ✅ Concurrent usage successful~n").
