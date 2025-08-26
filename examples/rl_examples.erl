%%%-------------------------------------------------------------------
%%% @doc
%%% Reinforcement Learning Examples
%%% 
%%% This module demonstrates how to use SynapNIF for various RL algorithms
%%% including DQN, PPO, and A3C.
%%%
%%% @end
%%%-------------------------------------------------------------------
-module(rl_examples).

-export([
    dqn_cartpole/0,
    ppo_lunar_lander/0,
    a3c_atari/0,
    multi_agent_cooperation/0,
    curriculum_learning_example/0
]).

%%%===================================================================
%%% DQN (Deep Q-Network) Example - CartPole
%%%===================================================================

dqn_cartpole() ->
    logger:info("Starting DQN CartPole training"),
    
    %% Create DQN model configuration
    DQNConfig = #{
        type => dqn,
        state_dim => 4,      % CartPole observation space
        action_dim => 2,     % Left or right
        hidden_layers => [128, 128],
        learning_rate => 0.001,
        epsilon_start => 1.0,
        epsilon_end => 0.01,
        epsilon_decay => 0.995,
        gamma => 0.99,
        target_update_freq => 100
    },
    
    %% Start training state machine
    {ok, TrainPid} = ml_train_statem:start_link(torch),
    
    %% Create DQN model
    {ok, MainModel} = ml_train_statem:create_dqn_model(TrainPid, DQNConfig),
    {ok, TargetModel} = ml_train_statem:create_dqn_model(TrainPid, DQNConfig),
    
    %% Create replay buffer
    {ok, ReplayBuffer} = ml_train_statem:create_replay_buffer(TrainPid, 10000),
    
    %% Training parameters
    NumEpisodes = 1000,
    BatchSize = 32,
    Epsilon = maps:get(epsilon_start, DQNConfig),
    
    %% Training loop
    train_dqn_episodes(TrainPid, MainModel, TargetModel, ReplayBuffer, 
                       NumEpisodes, BatchSize, Epsilon, DQNConfig).

train_dqn_episodes(_TrainPid, _MainModel, _TargetModel, _ReplayBuffer, 0, _BatchSize, _Epsilon, _Config) ->
    logger:info("DQN training completed");
train_dqn_episodes(TrainPid, MainModel, TargetModel, ReplayBuffer, EpisodesLeft, BatchSize, Epsilon, Config) ->
    %% Run one episode
    {EpisodeReward, NewEpsilon} = run_dqn_episode(TrainPid, MainModel, ReplayBuffer, Epsilon, Config),
    
    %% Train on batch if we have enough experience
    case get_replay_buffer_size(ReplayBuffer) >= BatchSize of
        true ->
            {ok, Batch} = ml_train_statem:sample_batch(TrainPid, ReplayBuffer, BatchSize),
            ok = ml_train_statem:dqn_train_step(TrainPid, TargetModel, Batch, maps:get(gamma, Config));
        false ->
            ok
    end,
    
    %% Update target network periodically
    case (1000 - EpisodesLeft) rem maps:get(target_update_freq, Config) of
        0 -> update_target_network(TargetModel, MainModel);
        _ -> ok
    end,
    
    %% Log progress
    case EpisodesLeft rem 100 of
        0 -> logger:info("Episode ~p: Reward = ~p, Epsilon = ~.3f", 
                        [1000 - EpisodesLeft, EpisodeReward, NewEpsilon]);
        _ -> ok
    end,
    
    train_dqn_episodes(TrainPid, MainModel, TargetModel, ReplayBuffer, 
                       EpisodesLeft - 1, BatchSize, NewEpsilon, Config).

run_dqn_episode(TrainPid, Model, ReplayBuffer, Epsilon, Config) ->
    %% Initialize environment (mock CartPole)
    State = cartpole_reset(),
    EpisodeReward = 0,
    
    %% Run episode
    {FinalReward, NewEpsilon} = run_dqn_steps(TrainPid, Model, ReplayBuffer, State, 
                                             EpisodeReward, Epsilon, Config, 200),
    {FinalReward, NewEpsilon}.

run_dqn_steps(_TrainPid, _Model, _ReplayBuffer, _State, EpisodeReward, Epsilon, _Config, 0) ->
    {EpisodeReward, Epsilon};
run_dqn_steps(TrainPid, Model, ReplayBuffer, State, EpisodeReward, Epsilon, Config, StepsLeft) ->
    %% Create state tensor
    {ok, StateTensor} = synapnif:torch_create_tensor_from_list(State, [1, 4]),
    
    %% Get Q-values
    {ok, QValues} = synapnif:dqn_forward(Model, StateTensor),
    
    %% Epsilon-greedy action selection
    Action = case rand:uniform() < Epsilon of
        true -> rand:uniform(2) - 1;  % Random action (0 or 1)
        false -> 
            {ok, ActionIdx} = synapnif:epsilon_greedy_action(QValues, 0.0),
            ActionIdx
    end,
    
    %% Take action in environment
    {NextState, Reward, Done} = cartpole_step(State, Action),
    
    %% Store experience
    {ok, NextStateTensor} = synapnif:torch_create_tensor_from_list(NextState, [1, 4]),
    ok = ml_train_statem:add_experience(TrainPid, ReplayBuffer, StateTensor, Action, Reward, NextStateTensor, Done),
    
    %% Update epsilon
    NewEpsilon = max(maps:get(epsilon_end, Config), Epsilon * maps:get(epsilon_decay, Config)),
    
    case Done of
        true ->
            {EpisodeReward + Reward, NewEpsilon};
        false ->
            run_dqn_steps(TrainPid, Model, ReplayBuffer, NextState, 
                         EpisodeReward + Reward, NewEpsilon, Config, StepsLeft - 1)
    end.

%%%===================================================================
%%% PPO (Proximal Policy Optimization) Example - Lunar Lander
%%%===================================================================

ppo_lunar_lander() ->
    logger:info("Starting PPO Lunar Lander training"),
    
    %% PPO model configuration
    PPOConfig = #{
        type => ppo,
        state_dim => 8,      % Lunar Lander observation space
        action_dim => 4,     % Four discrete actions
        hidden_layers => [64, 64],
        learning_rate => 0.0003,
        clip_ratio => 0.2,
        value_coeff => 0.5,
        entropy_coeff => 0.01,
        gae_lambda => 0.95,
        gamma => 0.99
    },
    
    %% Start training state machine
    {ok, TrainPid} = ml_train_statem:start_link(torch),
    
    %% Create PPO model
    {ok, Model} = ml_train_statem:create_ppo_model(TrainPid, PPOConfig),
    
    %% Training parameters
    NumEpisodes = 2000,
    TrajectoriesPerUpdate = 2048,
    
    %% Training loop
    train_ppo_episodes(TrainPid, Model, NumEpisodes, TrajectoriesPerUpdate, PPOConfig).

train_ppo_episodes(_TrainPid, _Model, 0, _TrajectoriesPerUpdate, _Config) ->
    logger:info("PPO training completed");
train_ppo_episodes(TrainPid, Model, EpisodesLeft, TrajectoriesPerUpdate, Config) ->
    %% Collect trajectories
    Trajectories = collect_ppo_trajectories(TrainPid, Model, TrajectoriesPerUpdate),
    
    %% Compute advantages using GAE
    Advantages = compute_gae(Trajectories, maps:get(gae_lambda, Config), maps:get(gamma, Config)),
    
    %% PPO update
    ok = ml_train_statem:ppo_train_step(TrainPid, Trajectories, maps:get(clip_ratio, Config)),
    
    %% Log progress
    case EpisodesLeft rem 100 of
        0 -> 
            AvgReward = compute_average_reward(Trajectories),
            logger:info("Episode ~p: Average Reward = ~.2f", [2000 - EpisodesLeft, AvgReward]);
        _ -> ok
    end,
    
    train_ppo_episodes(TrainPid, Model, EpisodesLeft - 1, TrajectoriesPerUpdate, Config).

collect_ppo_trajectories(TrainPid, Model, NumSteps) ->
    State = lunar_lander_reset(),
    collect_trajectory_steps(TrainPid, Model, State, NumSteps, []).

collect_trajectory_steps(_TrainPid, _Model, _State, 0, Acc) ->
    lists:reverse(Acc);
collect_trajectory_steps(TrainPid, Model, State, StepsLeft, Acc) ->
    %% Create state tensor
    {ok, StateTensor} = synapnif:torch_create_tensor_from_list(State, [1, 8]),
    
    %% Get action probabilities and value
    {ok, {ActionProbs, Value}} = ml_train_statem:actor_critic_forward(TrainPid, StateTensor),
    
    %% Sample action from probability distribution
    Action = sample_categorical(ActionProbs),
    
    %% Take action
    {NextState, Reward, Done} = lunar_lander_step(State, Action),
    
    Step = #{
        state => State,
        action => Action,
        reward => Reward,
        value => Value,
        log_prob => math:log(get_action_prob(ActionProbs, Action)),
        done => Done
    },
    
    NewAcc = [Step | Acc],
    case Done of
        true ->
            % Episode finished, start new one
            NewState = lunar_lander_reset(),
            collect_trajectory_steps(TrainPid, Model, NewState, StepsLeft - 1, NewAcc);
        false ->
            collect_trajectory_steps(TrainPid, Model, NextState, StepsLeft - 1, NewAcc)
    end.

%%%===================================================================
%%% A3C (Asynchronous Advantage Actor-Critic) Example - Atari
%%%===================================================================

a3c_atari() ->
    logger:info("Starting A3C Atari training"),
    
    %% A3C model configuration
    A3CConfig = #{
        type => a3c,
        state_dim => [84, 84, 4],  % Preprocessed Atari frames
        action_dim => 6,           % Atari action space
        hidden_layers => [512],
        learning_rate => 0.0001,
        entropy_coeff => 0.01,
        value_coeff => 0.5,
        max_grad_norm => 0.5
    },
    
    %% Start global model
    {ok, GlobalTrainPid} = ml_train_statem:start_link(torch),
    {ok, GlobalModel} = ml_train_statem:create_a3c_model(GlobalTrainPid, A3CConfig),
    
    %% Start multiple worker processes
    NumWorkers = 8,
    WorkerPids = [spawn_a3c_worker(GlobalModel, A3CConfig, WorkerId) 
                  || WorkerId <- lists:seq(1, NumWorkers)],
    
    %% Monitor workers
    monitor_a3c_workers(WorkerPids),
    
    logger:info("A3C training with ~p workers started", [NumWorkers]).

spawn_a3c_worker(GlobalModel, Config, WorkerId) ->
    spawn(fun() ->
        %% Create local model (copy of global)
        {ok, LocalTrainPid} = ml_train_statem:start_link(torch),
        {ok, LocalModel} = ml_train_statem:create_a3c_model(LocalTrainPid, Config),
        
        %% Sync with global model
        sync_a3c_model(LocalModel, GlobalModel),
        
        %% Worker training loop
        a3c_worker_loop(LocalTrainPid, LocalModel, GlobalModel, WorkerId, 0)
    end).

a3c_worker_loop(LocalTrainPid, LocalModel, GlobalModel, WorkerId, Episode) ->
    %% Collect local trajectory
    Environment = atari_create_env(WorkerId),
    Trajectory = collect_a3c_trajectory(LocalTrainPid, LocalModel, Environment, 20),
    
    %% Compute gradients
    Gradients = compute_a3c_gradients(LocalTrainPid, LocalModel, Trajectory),
    
    %% Apply gradients to global model (this would need additional NIF support)
    apply_gradients_to_global(GlobalModel, Gradients),
    
    %% Sync local model with global
    sync_a3c_model(LocalModel, GlobalModel),
    
    %% Log progress
    case Episode rem 100 of
        0 ->
            TotalReward = compute_trajectory_reward(Trajectory),
            logger:info("Worker ~p, Episode ~p: Reward = ~.2f", [WorkerId, Episode, TotalReward]);
        _ -> ok
    end,
    
    a3c_worker_loop(LocalTrainPid, LocalModel, GlobalModel, WorkerId, Episode + 1).

%%%===================================================================
%%% Multi-Agent Cooperation Example
%%%===================================================================

multi_agent_cooperation() ->
    logger:info("Starting multi-agent cooperation training"),
    
    %% Multi-agent configuration
    NumAgents = 4,
    AgentConfig = #{
        type => ppo,
        state_dim => 12,     % Extended state including other agents
        action_dim => 5,     % Multi-agent action space
        hidden_layers => [128, 64],
        learning_rate => 0.0003,
        cooperation_reward => 0.1
    },
    
    %% Create agents
    Agents = [create_agent(AgentId, AgentConfig) || AgentId <- lists:seq(1, NumAgents)],
    
    %% Training loop
    NumEpisodes = 1000,
    train_multi_agent_episodes(Agents, NumEpisodes, AgentConfig).

create_agent(AgentId, Config) ->
    {ok, TrainPid} = ml_train_statem:start_link(torch),
    {ok, Model} = ml_train_statem:create_ppo_model(TrainPid, Config),
    #{id => AgentId, train_pid => TrainPid, model => Model}.

train_multi_agent_episodes(_Agents, 0, _Config) ->
    logger:info("Multi-agent training completed");
train_multi_agent_episodes(Agents, EpisodesLeft, Config) ->
    %% Collect experiences from all agents
    Experiences = [collect_agent_experience(Agent, Agents) || Agent <- Agents],
    
    %% Centralized training with cooperation rewards
    CombinedExperience = combine_experiences(Experiences),
    EnhancedExperience = add_cooperation_rewards(CombinedExperience, maps:get(cooperation_reward, Config)),
    
    %% Train each agent
    [train_agent_on_experience(Agent, EnhancedExperience) || Agent <- Agents],
    
    %% Log progress
    case EpisodesLeft rem 100 of
        0 ->
            TotalReward = compute_multi_agent_reward(Experiences),
            logger:info("Multi-agent Episode ~p: Total Reward = ~.2f", [1000 - EpisodesLeft, TotalReward]);
        _ -> ok
    end,
    
    train_multi_agent_episodes(Agents, EpisodesLeft - 1, Config).

%%%===================================================================
%%% Curriculum Learning Example
%%%===================================================================

curriculum_learning_example() ->
    logger:info("Starting curriculum learning example"),
    
    %% Define curriculum levels
    CurriculumLevels = [
        #{level => 1, difficulty => easy, episodes => 200, threshold => 150.0},
        #{level => 2, difficulty => medium, episodes => 300, threshold => 200.0},
        #{level => 3, difficulty => hard, episodes => 500, threshold => 250.0},
        #{level => 4, difficulty => expert, episodes => 1000, threshold => 300.0}
    ],
    
    %% Model configuration
    ModelConfig = #{
        type => dqn,
        state_dim => 8,
        action_dim => 4,
        hidden_layers => [256, 256],
        learning_rate => 0.0001,
        adaptive_lr => true
    },
    
    %% Start training
    {ok, TrainPid} = ml_train_statem:start_link(torch),
    {ok, Model} = ml_train_statem:create_dqn_model(TrainPid, ModelConfig),
    
    %% Train through curriculum
    train_curriculum_levels(TrainPid, Model, CurriculumLevels).

train_curriculum_levels(_TrainPid, _Model, []) ->
    logger:info("Curriculum learning completed");
train_curriculum_levels(TrainPid, Model, [Level | RestLevels]) ->
    #{level := LevelNum, difficulty := Difficulty, episodes := Episodes, threshold := Threshold} = Level,
    
    logger:info("Starting curriculum level ~p (~p)", [LevelNum, Difficulty]),
    
    %% Train on this level
    AverageReward = train_on_curriculum_level(TrainPid, Model, Level),
    
    %% Check if threshold is met
    case AverageReward >= Threshold of
        true ->
            logger:info("Level ~p completed! Average reward: ~.2f (threshold: ~.2f)", 
                       [LevelNum, AverageReward, Threshold]),
            train_curriculum_levels(TrainPid, Model, RestLevels);
        false ->
            logger:warning("Level ~p failed. Average reward: ~.2f (threshold: ~.2f). Repeating", 
                          [LevelNum, AverageReward, Threshold]),
            train_curriculum_levels(TrainPid, Model, [Level | RestLevels])
    end.

train_on_curriculum_level(TrainPid, Model, Level) ->
    #{episodes := Episodes, difficulty := Difficulty} = Level,
    
    %% Create environment with appropriate difficulty
    Environment = create_curriculum_environment(Difficulty),
    
    %% Train for specified episodes
    TotalReward = lists:foldl(fun(_Episode, AccReward) ->
        EpisodeReward = run_curriculum_episode(TrainPid, Model, Environment),
        AccReward + EpisodeReward
    end, 0.0, lists:seq(1, Episodes)),
    
    TotalReward / Episodes.

%%%===================================================================
%%% Helper Functions (Mock Implementations)
%%%===================================================================

%% Mock CartPole environment
cartpole_reset() ->
    [rand:uniform() - 0.5, rand:uniform() - 0.5, rand:uniform() - 0.5, rand:uniform() - 0.5].

cartpole_step(State, Action) ->
    %% Simplified CartPole dynamics
    [X, XDot, Theta, ThetaDot] = State,
    Force = case Action of 0 -> -10.0; 1 -> 10.0 end,
    
    %% Simple physics simulation
    NewXDot = XDot + Force * 0.02,
    NewX = X + NewXDot * 0.02,
    NewThetaDot = ThetaDot + (rand:uniform() - 0.5) * 0.1,
    NewTheta = Theta + NewThetaDot * 0.02,
    
    NextState = [NewX, NewXDot, NewTheta, NewThetaDot],
    
    %% Simple reward and done logic
    Reward = case abs(NewX) > 2.4 orelse abs(NewTheta) > 0.5 of
        true -> 0.0;
        false -> 1.0
    end,
    
    Done = abs(NewX) > 2.4 orelse abs(NewTheta) > 0.5,
    
    {NextState, Reward, Done}.

%% Mock Lunar Lander environment
lunar_lander_reset() ->
    [rand:uniform() - 0.5 || _ <- lists:seq(1, 8)].

lunar_lander_step(State, Action) ->
    %% Simplified Lunar Lander dynamics
    NextState = [S + (rand:uniform() - 0.5) * 0.1 || S <- State],
    Reward = -abs(lists:nth(1, State)) - abs(lists:nth(2, State)) + rand:uniform() * 10.0,
    Done = rand:uniform() < 0.01,  % Random episode termination
    {NextState, Reward, Done}.

%% Mock helper functions
get_replay_buffer_size(_ReplayBuffer) -> 1000.  % Mock implementation
update_target_network(_TargetModel, _MainModel) -> ok.  % Mock implementation
sample_categorical(Probs) when is_list(Probs) -> rand:uniform(length(Probs)) - 1.
get_action_prob(Probs, Action) when is_list(Probs) -> lists:nth(Action + 1, Probs).
compute_gae(_Trajectories, _Lambda, _Gamma) -> [].  % Mock implementation
compute_average_reward(_Trajectories) -> rand:uniform() * 100.0.  % Mock implementation
atari_create_env(_WorkerId) -> mock_atari_env.  % Mock implementation
collect_a3c_trajectory(_TrainPid, _Model, _Env, _Steps) -> [].  % Mock implementation
compute_a3c_gradients(_TrainPid, _Model, _Trajectory) -> [].  % Mock implementation
apply_gradients_to_global(_GlobalModel, _Gradients) -> ok.  % Mock implementation
sync_a3c_model(_LocalModel, _GlobalModel) -> ok.  % Mock implementation
compute_trajectory_reward(_Trajectory) -> rand:uniform() * 100.0.  % Mock implementation
monitor_a3c_workers(_WorkerPids) -> ok.  % Mock implementation
collect_agent_experience(_Agent, _AllAgents) -> [].  % Mock implementation
combine_experiences(Experiences) -> lists:flatten(Experiences).
add_cooperation_rewards(Experience, _CoopReward) -> Experience.  % Mock implementation
train_agent_on_experience(_Agent, _Experience) -> ok.  % Mock implementation
compute_multi_agent_reward(_Experiences) -> rand:uniform() * 200.0.  % Mock implementation
create_curriculum_environment(_Difficulty) -> mock_curriculum_env.  % Mock implementation
run_curriculum_episode(_TrainPid, _Model, _Environment) -> rand:uniform() * 100.0.  % Mock implementation
