-module(synapnif_SUITE).
-compile(export_all).

-include_lib("common_test/include/ct.hrl").

all() ->
    [
     test_nif_loading,
     test_model_creation,
     test_tensor_creation,
     test_torch_tensors,
     test_onnx_tensors,
     test_state_machine
    ].

init_per_suite(Config) ->
    application:start(synapnif),
    Config.

end_per_suite(_Config) ->
    application:stop(synapnif),
    ok.

test_nif_loading(_Config) ->
    %% Test that the NIF loads successfully
    {ok, _} = synapnif:create_model(torch),
    {ok, _} = synapnif:create_model(onnx).

test_model_creation(_Config) ->
    %% Test model creation for both backends
    {ok, TorchModel} = synapnif:create_model(torch),
    {ok, ONNXModel} = synapnif:create_model(onnx),
    
    %% Models should be references
    true = is_reference(TorchModel),
    true = is_reference(ONNXModel).

test_tensor_creation(_Config) ->
    %% Test tensor creation for both backends
    {ok, TorchTensor} = synapnif:create_tensor(torch, [2, 2]),
    {ok, ONNXTensor} = synapnif:create_tensor(onnx, [2, 2]),
    
    %% Tensors should be references
    true = is_reference(TorchTensor),
    true = is_reference(ONNXTensor).

test_torch_tensors(_Config) ->
    %% Test PyTorch tensor operations
    Data = [1.0, 2.0, 3.0, 4.0],
    Shape = [2, 2],
    
    {ok, Tensor} = synapnif:torch_create_tensor_from_list(Data, Shape),
    
    %% Test tensor to list conversion
    {ok, Data} = synapnif:torch_tensor_to_list(Tensor),
    
    %% Test shape retrieval
    {ok, Shape} = synapnif:torch_tensor_shape(Tensor),
    
    %% Test dtype retrieval
    {ok, _DataType} = synapnif:torch_tensor_dtype(Tensor).

test_onnx_tensors(_Config) ->
    %% Test ONNX tensor operations
    Data = [1.0, 2.0, 3.0, 4.0],
    Shape = [2, 2],
    
    {ok, Tensor} = synapnif:onnx_create_tensor_from_list(Data, Shape),
    
    %% Test tensor to list conversion
    {ok, Data} = synapnif:onnx_tensor_to_list(Tensor),
    
    %% Test shape retrieval
    {ok, Shape} = synapnif:onnx_tensor_shape(Tensor),
    
    %% Test dtype retrieval
    {ok, _DataType} = synapnif:onnx_tensor_dtype(Tensor).

test_state_machine(_Config) ->
    %% Test state machine functionality
    {ok, StateMachine} = ml_predict_statem:start_link(torch),
    
    %% Test model info retrieval
    Info = ml_predict_statem:get_model_info(StateMachine),
    #{backend := torch, loaded := false} = Info,
    
    %% Test tensor creation through state machine
    {ok, _Tensor} = ml_predict_statem:create_tensor(StateMachine, [2, 2]),
    
    %% Test tensor creation from data
    {ok, _Tensor2} = ml_predict_statem:create_tensor_from_data(StateMachine, [1.0, 2.0, 3.0, 4.0], [2, 2]),
    
    %% Clean up
    ml_predict_statem:stop(StateMachine).
