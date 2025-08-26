# Async Operations Guide

## Overview

SynapNIF uses a sophisticated asynchronous operation system to ensure that computationally intensive ML operations don't block the Erlang VM. This guide explains how the async mechanism works and how to use it effectively.

## Architecture

### Two-Layer Async System

SynapNIF implements a two-layer approach for handling asynchronous operations:

1. **Dirty NIF Layer**: C++ functions marked with `ERL_NIF_DIRTY_JOB_CPU_BOUND`
2. **Message Passing Layer**: Explicit threading with `enif_thread_create` and `enif_send`

### Pattern 1: Direct Dirty NIF Returns

For operations that complete quickly (< 1 second):

```cpp
// C++ Implementation
static ERL_NIF_TERM create_tensor_from_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    // ... tensor creation logic ...
    return make_ok(env, tensor_term);  // Direct return
}

// Function table entry
{"create_tensor_from_list", 2, create_tensor_from_list_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND}
```

```erlang
% Erlang Usage - synchronous call, but non-blocking for VM
{ok, TensorRef} = synap_torch_nif:create_tensor_from_list(Data, Shape).
```

### Pattern 2: Explicit Threading with Messaging

For long-running operations (training, large model inference):

```cpp
// C++ Implementation
static ERL_NIF_TERM train_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    // Create thread data
    TrainThreadData* data = new TrainThreadData();
    data->start_time = std::chrono::high_resolution_clock::now();
    // ... setup data ...
    
    if (!enif_self(env, &data->pid)) {
        delete data;
        return make_error(env, "Failed to get caller PID");
    }
    
    // Start worker thread
    int result = enif_thread_create(const_cast<char*>("train_thread"), &data->tid, 
                                   train_thread_func, data, nullptr);
    
    return enif_make_atom(env, "ok");  // Return immediately
}

// Worker thread function
static void* train_thread_func(void* arg) {
    TrainThreadData* data = static_cast<TrainThreadData*>(arg);
    
    // Perform actual computation
    // ... training logic ...
    
    // Send result back to Erlang
    ErlNifEnv* msg_env = enif_alloc_env();
    ERL_NIF_TERM result_msg = enif_make_tuple4(msg_env,
        enif_make_atom(msg_env, "torch_nif"),
        enif_make_atom(msg_env, "train_result"),
        enif_make_double(msg_env, final_loss),
        enif_make_long(msg_env, duration.count())
    );
    enif_send(nullptr, &data->pid, msg_env, result_msg);
    enif_free_env(msg_env);
    
    return nullptr;
}
```

```erlang
% Erlang Usage - async wrapper with receive block
train_async(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) ->
    case synap_torch_nif:train(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) of
        ok ->
            receive
                {torch_nif, train_result, FinalLoss, Duration} ->
                    {ok, FinalLoss, Duration};
                {torch_nif, train_error, Error} ->
                    {error, Error}
            after 120000 ->  % 2 minute timeout
                {error, <<"Training timeout">>}
            end;
        Error ->
            Error
    end.
```

## Message Format

All async messages follow a consistent format:

```erlang
% Success messages
{Backend, Operation, Result, Duration}
{torch_nif, train_result, 0.001, 1500000}      % Loss, Duration in microseconds
{torch_nif, predict_result, TensorRef, 5000}   % Output tensor, Duration
{onnx_nif, inference_result, TensorRef, 2000}  % Output tensor, Duration

% Error messages  
{Backend, Operation, Error}
{torch_nif, train_error, <<"Model not loaded">>}
{torch_nif, predict_error, <<"Invalid input shape">>}
{onnx_nif, inference_error, <<"Session not created">>}
```

## State Machine Integration

The async operations integrate seamlessly with the state machine architecture:

```erlang
% In ml_train_statem.erl
handle_event({call, From}, {train, InputData, TargetData, Params}, ready, Data) ->
    #data{model_ref = ModelRef} = Data,
    
    % Start async training
    case synapnif:torch_train_async(ModelRef, InputData, TargetData, 
                                   maps:get(learning_rate, Params), 
                                   maps:get(epochs, Params)) of
        {ok, Loss, Duration} ->
            % Training completed successfully
            NewData = Data#data{training_in_progress = false},
            {next_state, ready, NewData, [{reply, From, {ok, Loss}}]};
        {error, Reason} ->
            % Training failed
            {keep_state_and_data, [{reply, From, {error, Reason}}]}
    end;

% Async training that changes state
handle_event({call, From}, {train_async, InputData, TargetData, Params}, ready, Data) ->
    #data{model_ref = ModelRef} = Data,
    
    % Start async operation and change state
    spawn(fun() ->
        Result = synapnif:torch_train_async(ModelRef, InputData, TargetData, 
                                          maps:get(learning_rate, Params), 
                                          maps:get(epochs, Params)),
        gen_statem:cast(self(), {training_completed, From, Result})
    end),
    
    NewData = Data#data{training_in_progress = true},
    {next_state, training, NewData, [{reply, From, ok}]};

% Handle async completion
handle_event(cast, {training_completed, From, Result}, training, Data) ->
    NewData = Data#data{training_in_progress = false},
    case Result of
        {ok, Loss, Duration} ->
            {next_state, ready, NewData};
        {error, Reason} ->
            NewData2 = NewData#data{last_error = Reason},
            {next_state, ready, NewData2}
    end.
```

## Timeout Management

Different operations have different timeout requirements:

```erlang
% Short operations - 30 seconds
predict_async(ModelRef, InputTensor) ->
    case synap_torch_nif:predict(ModelRef, InputTensor) of
        ok ->
            receive
                {torch_nif, predict_result, OutputTensor, Duration} ->
                    {ok, OutputTensor, Duration};
                {torch_nif, predict_error, Error} ->
                    {error, Error}
            after 30000 ->
                {error, <<"Prediction timeout">>}
            end;
        Error ->
            Error
    end.

% Long operations - 2 minutes  
train_async(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) ->
    case synap_torch_nif:train(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) of
        ok ->
            receive
                {torch_nif, train_result, FinalLoss, Duration} ->
                    {ok, FinalLoss, Duration};
                {torch_nif, train_error, Error} ->
                    {error, Error}
            after 120000 ->
                {error, <<"Training timeout">>}
            end;
        Error ->
            Error
    end.

% Very long operations - 10 minutes
train_long_async(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) ->
    case synap_torch_nif:train(ModelRef, InputTensor, TargetTensor, LearningRate, Epochs) of
        ok ->
            receive
                {torch_nif, train_result, FinalLoss, Duration} ->
                    {ok, FinalLoss, Duration};
                {torch_nif, train_error, Error} ->
                    {error, Error}
            after 600000 ->  % 10 minutes
                {error, <<"Training timeout">>}
            end;
        Error ->
            Error
    end.
```

## Error Handling Patterns

### Graceful Degradation

```erlang
safe_predict(ModelRef, InputTensor) ->
    case catch predict_async(ModelRef, InputTensor) of
        {ok, Result, Duration} ->
            {ok, Result, Duration};
        {error, <<"Prediction timeout">>} ->
            % Try with simpler model or cached result
            fallback_predict(ModelRef, InputTensor);
        {error, Reason} ->
            {error, Reason};
        {'EXIT', Reason} ->
            {error, {crash, Reason}}
    end.
```

### Retry Logic

```erlang
predict_with_retry(ModelRef, InputTensor, MaxRetries) ->
    predict_with_retry(ModelRef, InputTensor, MaxRetries, 1).

predict_with_retry(_ModelRef, _InputTensor, MaxRetries, Attempt) when Attempt > MaxRetries ->
    {error, max_retries_exceeded};
predict_with_retry(ModelRef, InputTensor, MaxRetries, Attempt) ->
    case predict_async(ModelRef, InputTensor) of
        {ok, Result, Duration} ->
            {ok, Result, Duration};
        {error, <<"Prediction timeout">>} ->
            % Wait before retry
            timer:sleep(1000 * Attempt),
            predict_with_retry(ModelRef, InputTensor, MaxRetries, Attempt + 1);
        {error, Reason} ->
            {error, Reason}
    end.
```

## Performance Monitoring

### Operation Timing

All async operations return timing information:

```erlang
monitor_training_performance() ->
    StartTime = erlang:system_time(microsecond),
    
    {ok, Loss, OperationDuration} = train_async(ModelRef, Input, Target, 0.001, 100),
    
    EndTime = erlang:system_time(microsecond),
    TotalTime = EndTime - StartTime,
    OverheadTime = TotalTime - OperationDuration,
    
    io:format("Training completed:~n"),
    io:format("  Operation time: ~p μs (~.2f ms)~n", [OperationDuration, OperationDuration/1000]),
    io:format("  Total time: ~p μs (~.2f ms)~n", [TotalTime, TotalTime/1000]),
    io:format("  Overhead: ~p μs (~.2f ms)~n", [OverheadTime, OverheadTime/1000]),
    io:format("  Final loss: ~f~n", [Loss]).
```

### Batch Processing

Process multiple operations efficiently:

```erlang
batch_predict(ModelRef, InputTensors) ->
    % Start all predictions
    Refs = [begin
        Ref = make_ref(),
        spawn(fun() ->
            Result = predict_async(ModelRef, Input),
            self() ! {prediction_result, Ref, Result}
        end),
        {Ref, Input}
    end || Input <- InputTensors],
    
    % Collect results
    collect_batch_results(Refs, []).

collect_batch_results([], Acc) ->
    lists:reverse(Acc);
collect_batch_results([{Ref, Input} | Rest], Acc) ->
    receive
        {prediction_result, Ref, Result} ->
            collect_batch_results(Rest, [{Input, Result} | Acc])
    after 30000 ->
        {error, batch_timeout}
    end.
```

## Best Practices

### 1. Choose the Right Pattern

- Use **Pattern 1** (direct returns) for:
  - Tensor creation and manipulation
  - Simple model operations
  - Quick computations (< 1 second)

- Use **Pattern 2** (threading + messaging) for:
  - Model training
  - Large model inference
  - Long-running computations (> 1 second)

### 2. Handle Timeouts Appropriately

```erlang
% Don't use the same timeout for all operations
short_operation() ->
    receive
        {result, Data} -> Data
    after 5000 -> timeout  % 5 seconds for quick ops
    end.

training_operation() ->
    receive  
        {result, Data} -> Data
    after 300000 -> timeout  % 5 minutes for training
    end.
```

### 3. Monitor Resource Usage

```erlang
% Check system resources before starting heavy operations
check_system_resources() ->
    MemoryUsage = erlang:memory(total),
    ProcessCount = erlang:system_info(process_count),
    
    case {MemoryUsage > ?MAX_MEMORY, ProcessCount > ?MAX_PROCESSES} of
        {true, _} -> {error, high_memory_usage};
        {_, true} -> {error, too_many_processes};
        {false, false} -> ok
    end.
```

### 4. Graceful Shutdown

```erlang
% Implement proper cleanup for async operations
terminate(Reason, StateName, Data) ->
    % Cancel any ongoing async operations
    case Data#data.training_in_progress of
        true ->
            % Send cancellation signal or wait for completion
            io:format("Terminating during training, reason: ~p~n", [Reason]);
        false ->
            ok
    end,
    
    % Clean up resources
    case Data#data.model_ref of
        undefined -> ok;
        ModelRef -> synap_torch_nif:unload_model(ModelRef)
    end.
```

## Debugging Async Operations

### Message Tracing

```erlang
% Enable message tracing for debugging
debug_async_messages() ->
    erlang:trace(self(), true, [send, 'receive']),
    
    % Perform async operation
    Result = predict_async(ModelRef, InputTensor),
    
    % Disable tracing
    erlang:trace(self(), false, [send, 'receive']),
    
    Result.
```

### Timeout Analysis

```erlang
% Analyze timeout patterns
analyze_timeouts(Operation, Iterations) ->
    Results = [begin
        StartTime = erlang:system_time(microsecond),
        Result = Operation(),
        EndTime = erlang:system_time(microsecond),
        Duration = EndTime - StartTime,
        {Result, Duration}
    end || _ <- lists:seq(1, Iterations)],
    
    % Analyze results
    Durations = [D || {_, D} <- Results],
    AvgDuration = lists:sum(Durations) / length(Durations),
    MaxDuration = lists:max(Durations),
    MinDuration = lists:min(Durations),
    
    io:format("Timeout Analysis:~n"),
    io:format("  Average: ~.2f ms~n", [AvgDuration/1000]),
    io:format("  Maximum: ~.2f ms~n", [MaxDuration/1000]),
    io:format("  Minimum: ~.2f ms~n", [MinDuration/1000]).
```

## Examples

See [Async Examples](../examples/async/) for complete examples:
- Parallel model training
- Batch inference processing
- Long-running training jobs
- Error handling and recovery
- Performance monitoring
