# Reinforcement Learning with SynapNIF

## Overview

SynapNIF provides comprehensive support for reinforcement learning algorithms through both PyTorch and ONNX backends. This includes value-based methods (DQN, Double DQN), policy-based methods (REINFORCE, PPO), and actor-critic methods (A3C, SAC).

## Supported Algorithms

### Deep Q-Networks (DQN)

DQN learns a Q-function Q(s,a) that estimates the expected return for taking action a in state s.

```erlang
% Create DQN model
ModelDef = #{
    type => dqn,
    state_dim => 4,
    action_dim => 2,
    hidden_layers => [128, 128],
    learning_rate => 0.001
},
{ok, TrainPid} = ml_train_statem:start_link(torch),
{ok, ModelRef} = ml_train_statem:create_model(TrainPid, ModelDef).

% DQN Training Loop
train_dqn(TrainPid, ModelRef, Environment) ->
    Epsilon = 0.1,
    Gamma = 0.99,
    ReplayBuffer = create_replay_buffer(10000),
    
    % Collect experience
    State = environment:reset(Environment),
    collect_experience(TrainPid, ModelRef, Environment, State, ReplayBuffer, Epsilon),
    
    % Sample batch and train
    BatchSize = 32,
    {ok, Batch} = sample_replay_buffer(ReplayBuffer, BatchSize),
    {ok, Loss} = ml_train_statem:dqn_train_step(TrainPid, ModelRef, Batch, Gamma),
    
    io:format("DQN Loss: ~f~n", [Loss]).

collect_experience(TrainPid, ModelRef, Env, State, Buffer, Epsilon) ->
    % Get Q-values for current state
    {ok, StateTensor} = synap_torch_nif:create_tensor_from_list(State, [1, length(State)]),
    {ok, QValues} = ml_train_statem:predict(TrainPid, StateTensor),
    
    % Epsilon-greedy action selection
    Action = case rand:uniform() < Epsilon of
        true -> rand:uniform(action_space_size()) - 1;  % Random action
        false -> argmax(QValues)  % Greedy action
    end,
    
    % Take action and observe result
    {NextState, Reward, Done} = environment:step(Env, Action),
    
    % Store experience
    Experience = {State, Action, Reward, NextState, Done},
    add_to_replay_buffer(Buffer, Experience),
    
    case Done of
        true -> ok;
        false -> collect_experience(TrainPid, ModelRef, Env, NextState, Buffer, Epsilon)
    end.
```

### Policy Gradient Methods (REINFORCE, PPO)

Policy gradient methods directly optimize the policy π(a|s) to maximize expected returns.

```erlang
% Create PPO model
ModelDef = #{
    type => ppo,
    state_dim => 8,
    action_dim => 4,
    hidden_layers => [64, 64],
    learning_rate => 0.0003,
    clip_ratio => 0.2,
    value_coeff => 0.5,
    entropy_coeff => 0.01
},
{ok, TrainPid} = ml_train_statem:start_link(torch),
{ok, ModelRef} = ml_train_statem:create_model(TrainPid, ModelDef).

% PPO Training
train_ppo(TrainPid, ModelRef, Environment) ->
    % Collect trajectories
    Trajectories = collect_trajectories(TrainPid, ModelRef, Environment, 2048),
    
    % Compute advantages using GAE
    Advantages = compute_gae(Trajectories, 0.95, 0.99),
    
    % PPO update
    {ok, {PolicyLoss, ValueLoss, Entropy}} = 
        ml_train_statem:ppo_update(TrainPid, ModelRef, Trajectories, Advantages),
    
    io:format("PPO - Policy Loss: ~f, Value Loss: ~f, Entropy: ~f~n", 
              [PolicyLoss, ValueLoss, Entropy]).

collect_trajectories(TrainPid, ModelRef, Env, NumSteps) ->
    State = environment:reset(Env),
    collect_trajectory_steps(TrainPid, ModelRef, Env, State, NumSteps, []).

collect_trajectory_steps(_TrainPid, _ModelRef, _Env, _State, 0, Acc) ->
    lists:reverse(Acc);
collect_trajectory_steps(TrainPid, ModelRef, Env, State, StepsLeft, Acc) ->
    % Get action from policy
    {ok, StateTensor} = synap_torch_nif:create_tensor_from_list(State, [1, length(State)]),
    {ok, {ActionProbs, Value}} = ml_train_statem:actor_critic_forward(TrainPid, StateTensor),
    
    % Sample action from probability distribution
    Action = sample_categorical(ActionProbs),
    
    % Take action
    {NextState, Reward, Done} = environment:step(Env, Action),
    
    Step = #{
        state => State,
        action => Action,
        reward => Reward,
        value => Value,
        log_prob => math:log(lists:nth(Action + 1, ActionProbs)),
        done => Done
    },
    
    NewAcc = [Step | Acc],
    case Done of
        true ->
            % Episode finished, start new one
            NewState = environment:reset(Env),
            collect_trajectory_steps(TrainPid, ModelRef, Env, NewState, StepsLeft - 1, NewAcc);
        false ->
            collect_trajectory_steps(TrainPid, ModelRef, Env, NextState, StepsLeft - 1, NewAcc)
    end.
```

### Actor-Critic Methods (A3C, SAC)

Actor-critic methods combine value and policy learning.

```erlang
% Create A3C model
ModelDef = #{
    type => a3c,
    state_dim => 4,
    action_dim => 2,
    hidden_layers => [128, 128],
    learning_rate => 0.001,
    entropy_coeff => 0.01
},
{ok, TrainPid} = ml_train_statem:start_link(torch),
{ok, ModelRef} = ml_train_statem:create_model(TrainPid, ModelDef).

% A3C Training with multiple workers
train_a3c(GlobalModel, NumWorkers) ->
    WorkerPids = [spawn_worker(GlobalModel, WorkerId) || WorkerId <- lists:seq(1, NumWorkers)],
    monitor_workers(WorkerPids).

spawn_worker(GlobalModel, WorkerId) ->
    spawn(fun() ->
        % Create local model (copy of global)
        {ok, LocalPid} = ml_train_statem:start_link(torch),
        {ok, LocalModel} = ml_train_statem:copy_model(LocalPid, GlobalModel),
        
        % Worker training loop
        worker_loop(LocalPid, LocalModel, GlobalModel, WorkerId)
    end).

worker_loop(LocalPid, LocalModel, GlobalModel, WorkerId) ->
    % Collect experience with local model
    Environment = environment:create(WorkerId),
    Trajectory = collect_local_trajectory(LocalPid, LocalModel, Environment, 20),
    
    % Compute gradients
    {ok, Gradients} = ml_train_statem:compute_gradients(LocalPid, LocalModel, Trajectory),
    
    % Apply gradients to global model
    ok = ml_train_statem:apply_gradients(GlobalModel, Gradients),
    
    % Sync local model with global
    ok = ml_train_statem:sync_model(LocalPid, LocalModel, GlobalModel),
    
    worker_loop(LocalPid, LocalModel, GlobalModel, WorkerId).
```

## Environment Interface

SynapNIF expects environments to implement a standard interface:

```erlang
-module(my_environment).
-export([create/1, reset/1, step/2, render/1, close/1]).

% Create environment instance
create(Config) ->
    State = initialize_environment(Config),
    {ok, State}.

% Reset environment to initial state
reset(Env) ->
    InitialState = get_initial_state(),
    {ok, InitialState}.

% Take action and return (NextState, Reward, Done, Info)
step(Env, Action) ->
    NextState = apply_action(Env, Action),
    Reward = calculate_reward(Env, Action, NextState),
    Done = is_episode_finished(NextState),
    Info = get_debug_info(Env),
    {NextState, Reward, Done, Info}.

% Render environment (optional)
render(Env) ->
    display_environment(Env).

% Clean up resources
close(Env) ->
    cleanup_environment(Env),
    ok.
```

## Experience Replay

For off-policy algorithms like DQN:

```erlang
% Create replay buffer
create_replay_buffer(Capacity) ->
    {ok, Buffer} = synap_torch_nif:create_replay_buffer(Capacity),
    Buffer.

% Add experience
add_experience(Buffer, State, Action, Reward, NextState, Done) ->
    Experience = #{
        state => State,
        action => Action,
        reward => Reward,
        next_state => NextState,
        done => Done
    },
    ok = synap_torch_nif:add_experience(Buffer, Experience).

% Sample batch
sample_batch(Buffer, BatchSize) ->
    {ok, Batch} = synap_torch_nif:sample_batch(Buffer, BatchSize),
    Batch.
```

## Hyperparameter Tuning

```erlang
% Define hyperparameter search space
SearchSpace = #{
    learning_rate => {log_uniform, 1.0e-5, 1.0e-2},
    batch_size => {choice, [16, 32, 64, 128]},
    hidden_size => {choice, [64, 128, 256]},
    epsilon => {uniform, 0.01, 0.3},
    gamma => {uniform, 0.9, 0.999}
},

% Run hyperparameter optimization
{ok, BestParams} = hyperopt:optimize(SearchSpace, fun train_and_evaluate/1, 100),
io:format("Best hyperparameters: ~p~n", [BestParams]).

train_and_evaluate(Params) ->
    % Train model with given parameters
    {ok, TrainPid} = ml_train_statem:start_link(torch),
    ModelDef = maps:merge(base_model_def(), Params),
    {ok, ModelRef} = ml_train_statem:create_model(TrainPid, ModelDef),
    
    % Training loop
    FinalReward = training_loop(TrainPid, ModelRef, 1000),
    
    % Return negative reward (hyperopt minimizes)
    -FinalReward.
```

## Common RL Patterns

### Multi-Agent RL

```erlang
% Create multiple agents
NumAgents = 4,
Agents = [create_agent(AgentId) || AgentId <- lists:seq(1, NumAgents)],

% Centralized training, decentralized execution
train_multi_agent(Agents, Environment) ->
    % Collect experiences from all agents
    Experiences = [collect_agent_experience(Agent, Environment) || Agent <- Agents],
    
    % Centralized training
    CombinedExperience = combine_experiences(Experiences),
    [train_agent(Agent, CombinedExperience) || Agent <- Agents].
```

### Curriculum Learning

```erlang
% Start with simple tasks and gradually increase difficulty
train_with_curriculum(TrainPid, ModelRef, TaskLevels) ->
    lists:foldl(fun(Level, Acc) ->
        Environment = create_environment(Level),
        Reward = train_on_level(TrainPid, ModelRef, Environment, 1000),
        
        % Only advance if performance threshold is met
        case Reward > get_threshold(Level) of
            true -> 
                io:format("Level ~p completed with reward ~f~n", [Level, Reward]),
                Acc + 1;
            false ->
                io:format("Level ~p failed, repeating...~n", [Level]),
                train_with_curriculum(TrainPid, ModelRef, [Level | TaskLevels])
        end
    end, 0, TaskLevels).
```

## Examples

See [RL Examples](../examples/reinforcement_learning/) for complete implementations of:
- CartPole with DQN
- LunarLander with PPO  
- Atari games with A3C
- Continuous control with SAC
- Multi-agent cooperation tasks
