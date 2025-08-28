-module(onnx_tensor).

%% API exports
-export([
    new/1,
    new/2,
    from_list/2,
    to_list/1,
    shape/1,
    dtype/1,
    size/1,
    reshape/2,
    zeros/1,
    ones/1,
    rand/1
]).

-type tensor() :: reference().
-type shape() :: [integer()].
-type dtype() :: float32 | float64 | int32 | int64 | bool.

%% @doc Create a new zero tensor with given shape
-spec new(Shape :: shape()) -> {ok, tensor()} | {error, term()}.
new(Shape) ->
    % Calculate total size and create zeros data
    Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
    ZerosData = lists:duplicate(Size, 0.0),
    synapnif:onnx_create_tensor(ZerosData, Shape, float32).

%% @doc Create a new tensor with given shape and data type
-spec new(Shape :: shape(), DataType :: dtype()) -> {ok, tensor()} | {error, term()}.
new(Shape, DataType) ->
    % Calculate total size and create zeros data
    Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
    ZerosData = lists:duplicate(Size, 0.0),
    synapnif:onnx_create_tensor(ZerosData, Shape, DataType).

%% @doc Create tensor from list of values
-spec from_list(Data :: [number()], Shape :: shape()) -> {ok, tensor()} | {error, term()}.
from_list(Data, Shape) ->
    synapnif:onnx_create_tensor(Data, Shape, float32).

%% @doc Convert tensor to list
-spec to_list(Tensor :: tensor()) -> {ok, [number()]} | {error, term()}.
to_list(Tensor) ->
    synapnif:onnx_tensor_to_list(Tensor).

%% @doc Get tensor shape
-spec shape(Tensor :: tensor()) -> {ok, shape()} | {error, term()}.
shape(Tensor) ->
    synapnif:onnx_tensor_shape(Tensor).

%% @doc Get tensor data type
-spec dtype(Tensor :: tensor()) -> {ok, dtype()} | {error, term()}.
dtype(_Tensor) ->
    % For now, ONNX tensors are always float32
    % TODO: Implement dtype detection in C++
    {ok, float32}.

%% @doc Get tensor size (total number of elements)
-spec size(Tensor :: tensor()) -> {ok, integer()} | {error, term()}.
size(Tensor) ->
    case shape(Tensor) of
        {ok, Shape} ->
            Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
            {ok, Size};
        Error ->
            Error
    end.

%% @doc Reshape tensor (conceptual - would need C++ implementation)
-spec reshape(Tensor :: tensor(), NewShape :: shape()) -> {ok, tensor()} | {error, term()}.
reshape(_Tensor, _NewShape) ->
    {error, "reshape not implemented yet"}.

%% @doc Create a tensor filled with zeros
-spec zeros(Shape :: shape()) -> {ok, tensor()} | {error, term()}.
zeros(Shape) ->
    Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
    Data = lists:duplicate(Size, 0.0),
    from_list(Data, Shape).

%% @doc Create a tensor filled with ones
-spec ones(Shape :: shape()) -> {ok, tensor()} | {error, term()}.
ones(Shape) ->
    Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
    Data = lists:duplicate(Size, 1.0),
    from_list(Data, Shape).

%% @doc Create a tensor filled with random values
-spec rand(Shape :: shape()) -> {ok, tensor()} | {error, term()}.
rand(Shape) ->
    Size = lists:foldl(fun(Dim, Acc) -> Dim * Acc end, 1, Shape),
    Data = [rand:uniform() || _ <- lists:seq(1, Size)],
    from_list(Data, Shape).
