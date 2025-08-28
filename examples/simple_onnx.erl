-module(simple_onnx).
-export([run/0]).

%% Simple ONNX example using actual SynapNIF ONNX functions
run() ->
    io:format("=== SynapNIF Simple ONNX Example ===~n"),
    
    %% Test ONNX Runtime version
    case synap_onnx_nif:get_onnx_version() of
        {ok, Version} ->
            io:format("✅ ONNX Runtime version: ~s~n", [Version]);
        VersionError ->
            io:format("❌ Failed to get ONNX version: ~p~n", [VersionError]),
            error({onnx_version_failed, VersionError})
    end,
    
    %% Test basic ONNX functionality
    case synap_onnx_nif:test_onnx() of
        {ok, Result} ->
            io:format("✅ ONNX test passed: ~p~n", [Result]);
        TestError ->
            io:format("❌ ONNX test failed: ~p~n", [TestError])
    end,
    
    %% Show available functionality
    io:format("~n📋 Available ONNX Operations:~n"),
    io:format("  • load_model/1    - Load ONNX model from file~n"),
    io:format("  • unload_model/1  - Unload a loaded model~n"),
    io:format("  • create_session/2 - Create inference session~n"),
    io:format("  • destroy_session/1 - Destroy inference session~n"),
    io:format("  • run_inference/3 - Run model inference~n"),
    io:format("  • get_input_names/1 - Get model input names~n"),
    io:format("  • get_output_names/1 - Get model output names~n"),
    
    %% Note about model loading
    io:format("~n📝 To use ONNX models:~n"),
    io:format("   1. Save a model as model.onnx~n"),
    io:format("   2. {ok, Model} = synap_onnx_nif:load_model(<<\"path/to/model.onnx\">>)~n"),
    io:format("   3. {ok, Session} = synap_onnx_nif:create_session(Model, [])~n"),
    io:format("   4. {ok, Outputs} = synap_onnx_nif:run_inference(Session, Inputs, OutputNames)~n"),
    
    %% Check for example models
    ExamplePaths = [
        "/tmp/synap_data/mnist/model/mnist-8.onnx",
        "models/example.onnx",
        "test_model.onnx"
    ],
    
    io:format("~n🔍 Checking for example models:~n"),
    lists:foreach(fun(Path) ->
        case filelib:is_file(Path) of
            true -> 
                io:format("  ✅ Found: ~s~n", [Path]),
                test_model_loading(Path);
            false -> 
                io:format("  ❌ Not found: ~s~n", [Path])
        end
    end, ExamplePaths),
    
    io:format("~n✅ Simple ONNX example completed!~n").

%% Helper function to test model loading if file exists
test_model_loading(Path) ->
    try
        case synap_onnx_nif:load_model(list_to_binary(Path)) of
            {ok, Model} ->
                io:format("    📋 Model loaded successfully: ~p~n", [Model]),
                
                %% Get model info
                case synap_onnx_nif:get_model_info(Model) of
                    {ok, Info} ->
                        io:format("    📊 Model info: ~p~n", [Info]);
                    InfoError ->
                        io:format("    ⚠️  Model info error: ~p~n", [InfoError])
                end,
                
                %% Clean up
                case synap_onnx_nif:unload_model(Model) of
                    ok ->
                        io:format("    🗑️  Model unloaded~n");
                    UnloadError ->
                        io:format("    ⚠️  Unload error: ~p~n", [UnloadError])
                end;
            LoadError ->
                io:format("    ❌ Failed to load: ~p~n", [LoadError])
        end
    catch
        Class:Reason ->
            io:format("    💥 Exception: ~p:~p~n", [Class, Reason])
    end.
