-module(test_dirty_nif).
-export([test_async/0]).

test_async() ->
    io:format("Starting dirty NIF test...~n"),
    
    % Test dirty NIF tensor creation (already async due to ERL_NIF_DIRTY_JOB_CPU_BOUND)
    case synapnif:create_tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]) of  % 6 values in 2x3 shape
        {ok, TensorRef} ->
            io:format("✓ Dirty NIF tensor creation successful: ~p~n", [TensorRef]);
        {error, Reason} ->
            io:format("✗ Dirty NIF tensor creation failed: ~p~n", [Reason])
    end,
    
    % Test dirty NIF model loading (already async due to ERL_NIF_DIRTY_JOB_CPU_BOUND)
    case synapnif:load_model(torch, <<"nonexistent_model.pt">>) of
        {ok, ModelRef} ->
            io:format("✓ Dirty NIF model loading successful: ~p~n", [ModelRef]);
        {error, Reason2} ->
            io:format("✗ Dirty NIF model loading failed (expected file not found): ~p~n", [Reason2])
    end,
    
    % Test PyTorch version (synchronous function)
    case synapnif:get_torch_version() of
        {ok, Version} ->
            io:format("✓ PyTorch version: ~s~n", [Version]);
        {error, Reason3} ->
            io:format("✗ PyTorch version check failed: ~p~n", [Reason3])
    end,
    
    io:format("Dirty NIF test completed.~n").
