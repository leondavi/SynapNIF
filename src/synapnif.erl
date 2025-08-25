-module(synapnif).

-export([
    % Model management
    create_model/1,
    load_model/2,
    predict/2,
    
    % Tensor management
    create_tensor/2,
    
    % PyTorch specific functions
    torch_create_tensor_from_list/2,
    torch_tensor_to_list/1,
    torch_tensor_shape/1,
    torch_tensor_dtype/1,
    
    % ONNX specific functions
    onnx_create_tensor_from_list/2,
    onnx_tensor_to_list/1,
    onnx_tensor_shape/1,
    onnx_tensor_dtype/1
]).

-on_load(init/0).

%% @doc Initialize the NIF library
init() ->
    SoName = case code:priv_dir(?MODULE) of
        {error, bad_name} ->
            case filelib:is_dir(filename:join(["..", priv])) of
                true ->
                    filename:join(["..", priv, ?MODULE]);
                _ ->
                    filename:join([priv, ?MODULE])
            end;
        Dir ->
            filename:join(Dir, ?MODULE)
    end,
    erlang:load_nif(SoName, 0).

%% @doc Create a new ML model instance
%% @param Backend - torch | onnx
-spec create_model(Backend :: torch | onnx) -> {ok, Model :: reference()} | {error, Reason :: string()}.
create_model(_Backend) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Load a model from file
%% @param Model - Model reference from create_model/1
%% @param Path - Path to the model file
-spec load_model(Model :: reference(), Path :: string()) -> ok | {error, Reason :: string()}.
load_model(_Model, _Path) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Run prediction with the model
%% @param Model - Model reference
%% @param Inputs - List of tensor references
-spec predict(Model :: reference(), Inputs :: [reference()]) -> 
    {ok, Outputs :: [reference()]} | {error, Reason :: string()}.
predict(_Model, _Inputs) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Create a new tensor with given shape
%% @param Backend - torch | onnx
%% @param Shape - List of dimensions
-spec create_tensor(Backend :: torch | onnx, Shape :: [integer()]) -> 
    {ok, Tensor :: reference()} | {error, Reason :: string()}.
create_tensor(_Backend, _Shape) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% PyTorch specific functions

%% @doc Create a PyTorch tensor from list of values
%% @param Data - Flat list of numbers
%% @param Shape - List of dimensions
-spec torch_create_tensor_from_list(Data :: [number()], Shape :: [integer()]) -> 
    {ok, Tensor :: reference()} | {error, Reason :: string()}.
torch_create_tensor_from_list(_Data, _Shape) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Convert PyTorch tensor to list
-spec torch_tensor_to_list(Tensor :: reference()) -> 
    {ok, Data :: [number()]} | {error, Reason :: string()}.
torch_tensor_to_list(_Tensor) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Get PyTorch tensor shape
-spec torch_tensor_shape(Tensor :: reference()) -> 
    {ok, Shape :: [integer()]} | {error, Reason :: string()}.
torch_tensor_shape(_Tensor) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Get PyTorch tensor data type
-spec torch_tensor_dtype(Tensor :: reference()) -> 
    {ok, DataType :: atom()} | {error, Reason :: string()}.
torch_tensor_dtype(_Tensor) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% ONNX specific functions

%% @doc Create an ONNX tensor from list of values
%% @param Data - Flat list of numbers
%% @param Shape - List of dimensions
-spec onnx_create_tensor_from_list(Data :: [number()], Shape :: [integer()]) -> 
    {ok, Tensor :: reference()} | {error, Reason :: string()}.
onnx_create_tensor_from_list(_Data, _Shape) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Convert ONNX tensor to list
-spec onnx_tensor_to_list(Tensor :: reference()) -> 
    {ok, Data :: [number()]} | {error, Reason :: string()}.
onnx_tensor_to_list(_Tensor) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Get ONNX tensor shape
-spec onnx_tensor_shape(Tensor :: reference()) -> 
    {ok, Shape :: [integer()]} | {error, Reason :: string()}.
onnx_tensor_shape(_Tensor) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).

%% @doc Get ONNX tensor data type
-spec onnx_tensor_dtype(Tensor :: reference()) -> 
    {ok, DataType :: atom()} | {error, Reason :: string()}.
onnx_tensor_dtype(_Tensor) ->
    erlang:nif_error({nif_not_loaded, ?MODULE}).
