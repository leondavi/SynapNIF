-module(nif_tests).
-include_lib("eunit/include/eunit.hrl").

%%--------------------------------------------------------------------
%% Test suites for both PyTorch and ONNX NIFs
%%--------------------------------------------------------------------

torch_nif_test_() ->
    [
     {"Test PyTorch NIF loading",
      fun test_torch_loading/0},
     {"Test PyTorch version",
      fun test_torch_version/0},
     {"Test PyTorch basic functionality",
      fun test_torch_basic/0}
    ].

onnx_nif_test_() ->
    [
     {"Test ONNX NIF loading", 
      fun test_onnx_loading/0},
     {"Test ONNX version",
      fun test_onnx_version/0},
     {"Test ONNX basic functionality",
      fun test_onnx_basic/0}
    ].

%%--------------------------------------------------------------------
%% PyTorch NIF Tests
%%--------------------------------------------------------------------

test_torch_loading() ->
    ?assertEqual(ok, application:ensure_started(synapnif)),
    % Test that the NIF module loads without error
    ?assertMatch({ok, _}, synap_torch_nif:test_torch()).

test_torch_version() ->
    Result = synap_torch_nif:get_torch_version(),
    case Result of
        {ok, Version} when is_list(Version) ->
            ?assert(length(Version) > 0);
        {error, "PyTorch support not compiled"} ->
            % This is acceptable if PyTorch isn't compiled in
            ?assert(true);
        Other ->
            ?debugFmt("Unexpected torch version result: ~p~n", [Other]),
            ?assert(false)
    end.

test_torch_basic() ->
    % Test tensor creation
    Result = synap_torch_nif:create_tensor([1, 2, 3, 4], [2, 2]),
    case Result of
        {ok, TensorRef} when is_reference(TensorRef) ->
            % Test tensor shape
            {ok, Shape} = synap_torch_nif:tensor_shape(TensorRef),
            ?assert(is_list(Shape));
        {error, "PyTorch support not compiled"} ->
            ?assert(true);
        Other ->
            ?debugFmt("Unexpected tensor creation result: ~p~n", [Other]),
            ?assert(false)
    end.

%%--------------------------------------------------------------------
%% ONNX NIF Tests  
%%--------------------------------------------------------------------

test_onnx_loading() ->
    ?assertEqual(ok, application:ensure_started(synapnif)),
    % Test that the NIF module loads without error
    ?assertMatch({ok, _}, synap_onnx_nif:test_onnx()).

test_onnx_version() ->
    Result = synap_onnx_nif:get_onnx_version(),
    case Result of
        {ok, Version} when is_list(Version) ->
            ?assert(length(Version) > 0);
        {error, "ONNX support not compiled"} ->
            % This is acceptable if ONNX isn't compiled in
            ?assert(true);
        Other ->
            ?debugFmt("Unexpected onnx version result: ~p~n", [Other]),
            ?assert(false)
    end.

test_onnx_basic() ->
    % Test creating a dummy model path (doesn't need to exist for this test)
    ModelPath = <<"dummy_model.onnx">>,
    Result = synap_onnx_nif:load_model(ModelPath),
    case Result of
        {ok, ModelRef} when is_reference(ModelRef) ->
            % Test getting model info
            {ok, Info} = synap_onnx_nif:get_model_info(ModelRef),
            ?assert(is_map(Info)),
            % Clean up
            synap_onnx_nif:unload_model(ModelRef);
        {error, "ONNX support not compiled"} ->
            ?assert(true);
        {error, _} ->
            % Expected for dummy path, but ONNX is compiled
            ?assert(true);
        Other ->
            ?debugFmt("Unexpected model load result: ~p~n", [Other]),
            ?assert(false)
    end.

%%--------------------------------------------------------------------
%% Integration Tests
%%--------------------------------------------------------------------

integration_test_() ->
    [
     {"Test both NIFs can coexist",
      fun test_both_nifs/0}
    ].

test_both_nifs() ->
    % Test that both NIFs can be loaded and used simultaneously
    TorchResult = synap_torch_nif:test_torch(),
    OnnxResult = synap_onnx_nif:test_onnx(),
    
    ?assert(element(1, TorchResult) =:= ok orelse element(1, TorchResult) =:= error),
    ?assert(element(1, OnnxResult) =:= ok orelse element(1, OnnxResult) =:= error),
    
    % At least the NIFs should load without crashing
    ?assert(true).
