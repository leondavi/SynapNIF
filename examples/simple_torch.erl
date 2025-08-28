-module(simple_torch).
-export([run/0]).

%% Simple PyTorch example using actual SynapNIF PyTorch functions
run() ->
    io:format("=== SynapNIF Simple PyTorch Example ===~n"),
    
    %% Test PyTorch version
    case synap_torch_nif:get_torch_version() of
        {ok, Version} ->
            io:format("✅ PyTorch version: ~s~n", [Version]);
        VersionError ->
            io:format("❌ Failed to get PyTorch version: ~p~n", [VersionError]),
            error({torch_version_failed, VersionError})
    end,
    
    %% Test basic PyTorch functionality
    case synap_torch_nif:test_torch() of
        {ok, Result} ->
            io:format("✅ PyTorch test passed: ~p~n", [Result]);
        TestError ->
            io:format("❌ PyTorch test failed: ~p~n", [TestError])
    end,
    
    %% Create tensors using available functions
    io:format("~n🔧 Creating tensors...~n"),
    
    %% Create tensor with shape and type
    case synap_torch_nif:create_tensor([2, 3], float32) of
        {ok, Tensor1} ->
            io:format("  ✅ Created tensor [2, 3]: ~p~n", [Tensor1]);
        TensorError ->
            io:format("  ❌ Failed to create tensor: ~p~n", [TensorError])
    end,
    
    %% Create tensor from data list
    case synap_torch_nif:create_tensor_from_list([1.0, 2.0, 3.0, 4.0], [2, 2]) of
        {ok, Tensor2} ->
            io:format("  ✅ Created tensor from list [2, 2]: ~p~n", [Tensor2]),
            
            %% Get tensor information
            case synap_torch_nif:tensor_shape(Tensor2) of
                {ok, Shape} ->
                    io:format("    📏 Tensor shape: ~p~n", [Shape]);
                ShapeError ->
                    io:format("    ❌ Shape error: ~p~n", [ShapeError])
            end,
            
            case synap_torch_nif:tensor_data(Tensor2) of
                {ok, Data} ->
                    io:format("    📊 Tensor data: ~p~n", [Data]);
                DataError ->
                    io:format("    ❌ Data error: ~p~n", [DataError])
            end;
        ListTensorError ->
            io:format("  ❌ Failed to create tensor from list: ~p~n", [ListTensorError])
    end,
    
    %% Show available functionality
    io:format("~n📋 Available PyTorch Operations:~n"),
    io:format("  • create_tensor/2        - Create tensor with shape and type~n"),
    io:format("  • create_tensor_from_list/2 - Create tensor from data list~n"),
    io:format("  • tensor_shape/1         - Get tensor shape~n"),
    io:format("  • tensor_data/1          - Get tensor data~n"),
    io:format("  • tensor_add/2, tensor_mul/2 - Mathematical operations~n"),
    io:format("  • relu/1, sigmoid/1, tanh/1  - Activation functions~n"),
    io:format("  • load_model/1           - Load PyTorch model from file~n"),
    
    %% Note about model loading
    io:format("~n📝 To use PyTorch models:~n"),
    io:format("   1. Save a model as model.pt~n"),
    io:format("   2. {ok, Model} = synap_torch_nif:load_model(<<\"path/to/model.pt\">>)~n"),
    io:format("   3. {ok, Output} = synap_torch_nif:forward(Model, InputTensor)~n"),
    
    %% Test mathematical operations if we have tensors
    test_tensor_operations(),
    
    io:format("~n✅ Simple PyTorch example completed!~n").

%% Helper function to test tensor operations
test_tensor_operations() ->
    io:format("~n🧮 Testing tensor operations...~n"),
    
    try
        %% Create two tensors for operations
        {ok, Tensor1} = synap_torch_nif:create_tensor_from_list([1.0, 2.0, 3.0, 4.0], [2, 2]),
        {ok, Tensor2} = synap_torch_nif:create_tensor_from_list([0.5, 1.0, 1.5, 2.0], [2, 2]),
        
        %% Test addition
        case synap_torch_nif:tensor_add(Tensor1, Tensor2) of
            {ok, AddResult} ->
                io:format("  ✅ Addition successful: ~p~n", [AddResult]);
            AddError ->
                io:format("  ❌ Addition failed: ~p~n", [AddError])
        end,
        
        %% Test multiplication
        case synap_torch_nif:tensor_mul(Tensor1, Tensor2) of
            {ok, MulResult} ->
                io:format("  ✅ Multiplication successful: ~p~n", [MulResult]);
            MulError ->
                io:format("  ❌ Multiplication failed: ~p~n", [MulError])
        end,
        
        %% Test ReLU activation
        case synap_torch_nif:relu(Tensor1) of
            {ok, ReluResult} ->
                io:format("  ✅ ReLU activation successful: ~p~n", [ReluResult]);
            ReluError ->
                io:format("  ❌ ReLU failed: ~p~n", [ReluError])
        end
        
    catch
        Class:Reason ->
            io:format("  💥 Operation test exception: ~p:~p~n", [Class, Reason])
    end.
