%%%-------------------------------------------------------------------
%%% @doc
%%% Basic Tensor Test Example
%%% 
%%% This module tests the most basic tensor functionality without 
%%% requiring model loading, to see what's actually working.
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(test_basic_tensors).

-export([run/0]).

run() ->
    logger:info("=== Basic Tensor Test ==="),
    
    % Test 1: Try direct NIF calls
    logger:info("Testing direct NIF calls..."),
    test_direct_nif_calls(),
    
    % Test 2: Try torch_tensor module
    logger:info("Testing torch_tensor module..."),
    test_torch_tensor_module(),
    
    % Test 3: Try synapnif module
    logger:info("Testing synapnif module..."),
    test_synapnif_module(),
    
    logger:info("Basic tensor test completed").

test_direct_nif_calls() ->
    try
        % Try to call the NIF directly to see what happens
        Result = synap_torch_nif:test_torch(),
        logger:info("Direct NIF test result: ~p", [Result])
    catch
        Error1:Reason1 ->
            logger:error("Direct NIF call failed: ~p:~p", [Error1, Reason1])
    end.

test_torch_tensor_module() ->
    try
        % Try to create a simple tensor
        case torch_tensor:from_list([1.0, 2.0, 3.0, 4.0], [2, 2]) of
            {ok, Tensor} ->
                logger:info("Successfully created tensor"),
                
                % Try to get its shape
                case torch_tensor:shape(Tensor) of
                    {ok, Shape} ->
                        logger:info("Tensor shape: ~p", [Shape]);
                    {error, ShapeError} ->
                        logger:error("Failed to get tensor shape: ~p", [ShapeError])
                end,
                
                % Try to convert back to list
                case torch_tensor:to_list(Tensor) of
                    {ok, Data} ->
                        logger:info("Tensor data: ~p", [Data]);
                    {error, DataError} ->
                        logger:error("Failed to get tensor data: ~p", [DataError])
                end;
            {error, Error} ->
                logger:error("Failed to create tensor: ~p", [Error])
        end
    catch
        Error2:Reason2 ->
            logger:error("torch_tensor module test failed: ~p:~p", [Error2, Reason2])
    end.

test_synapnif_module() ->
    try
        % Try to create a tensor using synapnif
        case synapnif:torch_create_tensor_from_list([1.0, 2.0], [1, 2]) of
            {ok, Tensor} ->
                logger:info("Successfully created tensor via synapnif"),
                
                % Try to get tensor information
                case synapnif:tensor_shape(Tensor) of
                    {ok, Shape} ->
                        logger:info("Tensor shape via synapnif: ~p", [Shape]);
                    {error, ShapeError} ->
                        logger:error("Failed to get tensor shape via synapnif: ~p", [ShapeError])
                end;
            {error, Error} ->
                logger:error("Failed to create tensor via synapnif: ~p", [Error])
        end
    catch
        Error3:Reason3 ->
            logger:error("synapnif module test failed: ~p:~p", [Error3, Reason3])
    end.
