# Transformer Models with SynapNIF

## Overview

SynapNIF provides comprehensive support for transformer architectures, including attention mechanisms, positional encodings, and pre-trained models like BERT and GPT. Both PyTorch and ONNX backends support transformer operations.

## Attention Mechanisms

### Multi-Head Attention

The core building block of transformers is multi-head attention:

```erlang
% Create attention layer
AttentionConfig = #{
    model_dim => 512,
    num_heads => 8,
    dropout_rate => 0.1,
    key_dim => 64,  % model_dim / num_heads
    value_dim => 64
},

{ok, TrainPid} = ml_train_statem:start_link(torch),
{ok, AttentionModel} = ml_train_statem:create_attention_layer(TrainPid, AttentionConfig).

% Apply multi-head attention
Query = create_tensor([BatchSize, SeqLen, ModelDim]),
Key = create_tensor([BatchSize, SeqLen, ModelDim]),  
Value = create_tensor([BatchSize, SeqLen, ModelDim]),

{ok, AttentionOutput} = ml_train_statem:multi_head_attention(
    TrainPid, AttentionModel, Query, Key, Value),

% AttentionOutput shape: [BatchSize, SeqLen, ModelDim]
```

### Self-Attention

For self-attention, Query, Key, and Value come from the same input:

```erlang
% Self-attention where Q=K=V=Input
Input = create_tensor([BatchSize, SeqLen, ModelDim]),
{ok, SelfAttentionOutput} = ml_train_statem:self_attention(
    TrainPid, AttentionModel, Input).
```

### Cross-Attention

For encoder-decoder architectures:

```erlang
% Cross-attention: Q from decoder, K,V from encoder
DecoderQuery = create_tensor([BatchSize, TargetLen, ModelDim]),
EncoderOutput = create_tensor([BatchSize, SourceLen, ModelDim]),

{ok, CrossAttentionOutput} = ml_train_statem:cross_attention(
    TrainPid, AttentionModel, DecoderQuery, EncoderOutput, EncoderOutput).
```

## Positional Encoding

Transformers need positional information since attention is permutation-invariant:

```erlang
% Sinusoidal positional encoding
PosEncConfig = #{
    max_seq_len => 5000,
    model_dim => 512
},

{ok, PosEncoder} = ml_train_statem:create_positional_encoder(TrainPid, PosEncConfig),

% Add positional encoding to input embeddings
InputEmbeddings = create_tensor([BatchSize, SeqLen, ModelDim]),
{ok, EncodedInput} = ml_train_statem:add_positional_encoding(
    TrainPid, PosEncoder, InputEmbeddings).
```

### Learnable Positional Embeddings

```erlang
% Learnable position embeddings (like BERT)
LearnablePosConfig = #{
    max_seq_len => 512,
    model_dim => 768
},

{ok, LearnablePosEmb} = ml_train_statem:create_learnable_position_embeddings(
    TrainPid, LearnablePosConfig),

Positions = lists:seq(0, SeqLen - 1),  % [0, 1, 2, ..., SeqLen-1]
{ok, PositionEmbeddings} = ml_train_statem:lookup_position_embeddings(
    TrainPid, LearnablePosEmb, Positions),

% Add to token embeddings
{ok, FinalEmbeddings} = synap_torch_nif:tensor_add(
    InputEmbeddings, PositionEmbeddings).
```

## Transformer Blocks

### Encoder Block

```erlang
create_encoder_block(TrainPid, Config) ->
    #{
        model_dim := ModelDim,
        num_heads := NumHeads,
        ff_dim := FFDim,
        dropout_rate := DropoutRate
    } = Config,
    
    % Multi-head self-attention
    {ok, SelfAttention} = ml_train_statem:create_attention_layer(TrainPid, #{
        model_dim => ModelDim,
        num_heads => NumHeads,
        dropout_rate => DropoutRate
    }),
    
    % Feed-forward network
    {ok, FeedForward} = ml_train_statem:create_feed_forward(TrainPid, #{
        input_dim => ModelDim,
        hidden_dim => FFDim,
        output_dim => ModelDim,
        dropout_rate => DropoutRate
    }),
    
    % Layer normalization
    {ok, LayerNorm1} = ml_train_statem:create_layer_norm(TrainPid, ModelDim),
    {ok, LayerNorm2} = ml_train_statem:create_layer_norm(TrainPid, ModelDim),
    
    #{
        self_attention => SelfAttention,
        feed_forward => FeedForward,
        layer_norm1 => LayerNorm1,
        layer_norm2 => LayerNorm2
    }.

encoder_block_forward(TrainPid, Block, Input, AttentionMask) ->
    #{
        self_attention := SelfAttention,
        feed_forward := FeedForward,
        layer_norm1 := LayerNorm1,
        layer_norm2 := LayerNorm2
    } = Block,
    
    % Self-attention with residual connection and layer norm
    {ok, AttentionOutput} = ml_train_statem:masked_self_attention(
        TrainPid, SelfAttention, Input, AttentionMask),
    {ok, AttentionResidual} = synap_torch_nif:tensor_add(Input, AttentionOutput),
    {ok, AttentionNorm} = ml_train_statem:layer_norm(TrainPid, LayerNorm1, AttentionResidual),
    
    % Feed-forward with residual connection and layer norm
    {ok, FFOutput} = ml_train_statem:feed_forward(TrainPid, FeedForward, AttentionNorm),
    {ok, FFResidual} = synap_torch_nif:tensor_add(AttentionNorm, FFOutput),
    {ok, FinalOutput} = ml_train_statem:layer_norm(TrainPid, LayerNorm2, FFResidual),
    
    {ok, FinalOutput}.
```

### Decoder Block

```erlang
create_decoder_block(TrainPid, Config) ->
    #{
        model_dim := ModelDim,
        num_heads := NumHeads,
        ff_dim := FFDim,
        dropout_rate := DropoutRate
    } = Config,
    
    % Masked self-attention
    {ok, MaskedSelfAttention} = ml_train_statem:create_attention_layer(TrainPid, #{
        model_dim => ModelDim,
        num_heads => NumHeads,
        dropout_rate => DropoutRate
    }),
    
    % Cross-attention
    {ok, CrossAttention} = ml_train_statem:create_attention_layer(TrainPid, #{
        model_dim => ModelDim,
        num_heads => NumHeads,
        dropout_rate => DropoutRate
    }),
    
    % Feed-forward network
    {ok, FeedForward} = ml_train_statem:create_feed_forward(TrainPid, #{
        input_dim => ModelDim,
        hidden_dim => FFDim,
        output_dim => ModelDim,
        dropout_rate => DropoutRate
    }),
    
    % Layer normalization layers
    {ok, LayerNorm1} = ml_train_statem:create_layer_norm(TrainPid, ModelDim),
    {ok, LayerNorm2} = ml_train_statem:create_layer_norm(TrainPid, ModelDim),
    {ok, LayerNorm3} = ml_train_statem:create_layer_norm(TrainPid, ModelDim),
    
    #{
        masked_self_attention => MaskedSelfAttention,
        cross_attention => CrossAttention,
        feed_forward => FeedForward,
        layer_norm1 => LayerNorm1,
        layer_norm2 => LayerNorm2,
        layer_norm3 => LayerNorm3
    }.

decoder_block_forward(TrainPid, Block, DecoderInput, EncoderOutput, SelfAttentionMask, CrossAttentionMask) ->
    #{
        masked_self_attention := MaskedSelfAttention,
        cross_attention := CrossAttention,
        feed_forward := FeedForward,
        layer_norm1 := LayerNorm1,
        layer_norm2 := LayerNorm2,
        layer_norm3 := LayerNorm3
    } = Block,
    
    % Masked self-attention
    {ok, SelfAttentionOutput} = ml_train_statem:masked_self_attention(
        TrainPid, MaskedSelfAttention, DecoderInput, SelfAttentionMask),
    {ok, SelfAttentionResidual} = synap_torch_nif:tensor_add(DecoderInput, SelfAttentionOutput),
    {ok, SelfAttentionNorm} = ml_train_statem:layer_norm(TrainPid, LayerNorm1, SelfAttentionResidual),
    
    % Cross-attention
    {ok, CrossAttentionOutput} = ml_train_statem:cross_attention(
        TrainPid, CrossAttention, SelfAttentionNorm, EncoderOutput, EncoderOutput, CrossAttentionMask),
    {ok, CrossAttentionResidual} = synap_torch_nif:tensor_add(SelfAttentionNorm, CrossAttentionOutput),
    {ok, CrossAttentionNorm} = ml_train_statem:layer_norm(TrainPid, LayerNorm2, CrossAttentionResidual),
    
    % Feed-forward
    {ok, FFOutput} = ml_train_statem:feed_forward(TrainPid, FeedForward, CrossAttentionNorm),
    {ok, FFResidual} = synap_torch_nif:tensor_add(CrossAttentionNorm, FFOutput),
    {ok, FinalOutput} = ml_train_statem:layer_norm(TrainPid, LayerNorm3, FFResidual),
    
    {ok, FinalOutput}.
```

## Pre-trained Models

### BERT (Bidirectional Encoder Representations from Transformers)

```erlang
% Load pre-trained BERT
BERTConfig = #{
    model_name => "bert-base-uncased",
    num_layers => 12,
    num_heads => 12,
    model_dim => 768,
    ff_dim => 3072,
    vocab_size => 30522,
    max_seq_len => 512
},

{ok, TrainPid} = ml_train_statem:start_link(torch),
{ok, BERTModel} = ml_train_statem:load_pretrained_bert(TrainPid, BERTConfig).

% Fine-tune BERT for classification
finetune_bert_classification(TrainPid, BERTModel, TrainData, NumClasses) ->
    % Add classification head
    {ok, ClassificationHead} = ml_train_statem:create_linear_layer(TrainPid, #{
        input_dim => 768,  % BERT hidden size
        output_dim => NumClasses
    }),
    
    % Training loop
    lists:foreach(fun(Batch) ->
        #{input_ids := InputIds, attention_mask := AttentionMask, labels := Labels} = Batch,
        
        % BERT forward pass
        {ok, {Logits, PooledOutput}} = ml_train_statem:bert_forward(
            TrainPid, BERTModel, InputIds, AttentionMask),
        
        % Classification
        {ok, ClassLogits} = ml_train_statem:linear(TrainPid, ClassificationHead, PooledOutput),
        
        % Compute loss and backpropagate
        {ok, Loss} = ml_train_statem:cross_entropy_loss(ClassLogits, Labels),
        ok = ml_train_statem:backward(TrainPid, Loss),
        ok = ml_train_statem:optimizer_step(TrainPid)
    end, TrainData).

% BERT for token classification (NER, POS tagging)
bert_token_classification(TrainPid, BERTModel, InputIds, AttentionMask) ->
    % Get token representations
    {ok, {TokenLogits, _PooledOutput}} = ml_train_statem:bert_forward(
        TrainPid, BERTModel, InputIds, AttentionMask),
    
    % Apply token classification head
    {ok, TokenClassificationHead} = ml_train_statem:get_token_classification_head(BERTModel),
    {ok, TokenPredictions} = ml_train_statem:linear(TrainPid, TokenClassificationHead, TokenLogits),
    
    {ok, TokenPredictions}.
```

### GPT (Generative Pre-trained Transformer)

```erlang
% Load pre-trained GPT
GPTConfig = #{
    model_name => "gpt2",
    num_layers => 12,
    num_heads => 12,
    model_dim => 768,
    ff_dim => 3072,
    vocab_size => 50257,
    max_seq_len => 1024
},

{ok, TrainPid} = ml_train_statem:start_link(torch),
{ok, GPTModel} = ml_train_statem:load_pretrained_gpt(TrainPid, GPTConfig).

% Text generation with GPT
generate_text(TrainPid, GPTModel, Prompt, GenerationConfig) ->
    #{
        max_length := MaxLength,
        temperature := Temperature,
        top_k := TopK,
        top_p := TopP,
        repetition_penalty := RepetitionPenalty
    } = GenerationConfig,
    
    % Tokenize prompt
    {ok, InputIds} = tokenize(Prompt),
    
    % Generate tokens one by one
    generate_tokens(TrainPid, GPTModel, InputIds, MaxLength, Temperature, TopK, TopP, RepetitionPenalty).

generate_tokens(TrainPid, GPTModel, InputIds, MaxLength, Temperature, TopK, TopP, RepPenalty) ->
    case length(InputIds) >= MaxLength of
        true -> InputIds;
        false ->
            % Forward pass
            {ok, Logits} = ml_train_statem:gpt_forward(TrainPid, GPTModel, InputIds),
            
            % Apply temperature scaling
            {ok, ScaledLogits} = synap_torch_nif:tensor_div_scalar(Logits, Temperature),
            
            % Apply repetition penalty
            {ok, PenalizedLogits} = apply_repetition_penalty(ScaledLogits, InputIds, RepPenalty),
            
            % Top-k and Top-p filtering
            {ok, FilteredLogits} = top_k_top_p_filtering(PenalizedLogits, TopK, TopP),
            
            % Sample next token
            {ok, Probs} = synap_torch_nif:softmax(FilteredLogits),
            NextToken = sample_categorical(Probs),
            
            % Add to sequence and continue
            NewInputIds = InputIds ++ [NextToken],
            generate_tokens(TrainPid, GPTModel, NewInputIds, MaxLength, Temperature, TopK, TopP, RepPenalty)
    end.

% Fine-tune GPT for specific tasks
finetune_gpt(TrainPid, GPTModel, TrainData, FinetuneConfig) ->
    #{
        learning_rate := LearningRate,
        num_epochs := NumEpochs,
        batch_size := BatchSize
    } = FinetuneConfig,
    
    % Set up optimizer
    ok = ml_train_statem:set_optimizer(TrainPid, #{
        type => adamw,
        learning_rate => LearningRate,
        weight_decay => 0.01
    }),
    
    % Training loop
    lists:foreach(fun(Epoch) ->
        EpochLoss = lists:foldl(fun(Batch, AccLoss) ->
            #{input_ids := InputIds, labels := Labels} = Batch,
            
            % Forward pass
            {ok, Logits} = ml_train_statem:gpt_forward(TrainPid, GPTModel, InputIds),
            
            % Compute loss (next token prediction)
            {ok, Loss} = ml_train_statem:language_modeling_loss(Logits, Labels),
            
            % Backward pass
            ok = ml_train_statem:backward(TrainPid, Loss),
            ok = ml_train_statem:optimizer_step(TrainPid),
            
            AccLoss + Loss
        end, 0.0, create_batches(TrainData, BatchSize)),
        
        AvgLoss = EpochLoss / length(TrainData),
        io:format("Epoch ~p, Average Loss: ~f~n", [Epoch, AvgLoss])
    end, lists:seq(1, NumEpochs)).
```

## Transformer Training Techniques

### Learning Rate Scheduling

```erlang
% Warmup + Cosine Annealing
setup_transformer_scheduler(TrainPid, Config) ->
    #{
        warmup_steps := WarmupSteps,
        max_lr := MaxLR,
        total_steps := TotalSteps
    } = Config,
    
    ok = ml_train_statem:set_lr_scheduler(TrainPid, #{
        type => warmup_cosine,
        warmup_steps => WarmupSteps,
        max_lr => MaxLR,
        total_steps => TotalSteps
    }).
```

### Gradient Clipping

```erlang
% Prevent gradient explosion in transformers
train_step_with_grad_clipping(TrainPid, Loss, MaxGradNorm) ->
    ok = ml_train_statem:backward(TrainPid, Loss),
    
    % Clip gradients
    {ok, GradNorm} = ml_train_statem:clip_grad_norm(TrainPid, MaxGradNorm),
    
    % Log gradient norm for monitoring
    case GradNorm > MaxGradNorm of
        true -> io:format("Warning: Gradient norm ~f exceeded limit ~f~n", [GradNorm, MaxGradNorm]);
        false -> ok
    end,
    
    ok = ml_train_statem:optimizer_step(TrainPid).
```

### Mixed Precision Training

```erlang
% Use automatic mixed precision for faster training
setup_mixed_precision(TrainPid) ->
    ok = ml_train_statem:enable_amp(TrainPid),
    {ok, GradScaler} = ml_train_statem:create_grad_scaler(TrainPid),
    GradScaler.

train_step_with_amp(TrainPid, GradScaler, Loss) ->
    % Scale loss to prevent underflow
    {ok, ScaledLoss} = ml_train_statem:scale_loss(GradScaler, Loss),
    
    % Backward pass with scaled loss
    ok = ml_train_statem:backward(TrainPid, ScaledLoss),
    
    % Unscale gradients and update
    ok = ml_train_statem:unscale_gradients(GradScaler, TrainPid),
    ok = ml_train_statem:clip_grad_norm(TrainPid, 1.0),
    ok = ml_train_statem:scaler_step(GradScaler, TrainPid),
    ok = ml_train_statem:scaler_update(GradScaler).
```

## Custom Transformer Architectures

### Vision Transformer (ViT)

```erlang
create_vision_transformer(TrainPid, Config) ->
    #{
        image_size := ImageSize,
        patch_size := PatchSize,
        num_classes := NumClasses,
        model_dim := ModelDim,
        num_layers := NumLayers,
        num_heads := NumHeads
    } = Config,
    
    NumPatches = (ImageSize div PatchSize) * (ImageSize div PatchSize),
    PatchDim = PatchSize * PatchSize * 3,  % RGB channels
    
    % Patch embedding
    {ok, PatchEmbedding} = ml_train_statem:create_linear_layer(TrainPid, #{
        input_dim => PatchDim,
        output_dim => ModelDim
    }),
    
    % Position embeddings
    {ok, PositionEmbeddings} = ml_train_statem:create_embedding_layer(TrainPid, #{
        num_embeddings => NumPatches + 1,  % +1 for CLS token
        embedding_dim => ModelDim
    }),
    
    % CLS token
    {ok, CLSToken} = ml_train_statem:create_parameter(TrainPid, [1, 1, ModelDim]),
    
    % Transformer encoder layers
    EncoderLayers = [create_encoder_block(TrainPid, #{
        model_dim => ModelDim,
        num_heads => NumHeads,
        ff_dim => ModelDim * 4,
        dropout_rate => 0.1
    }) || _ <- lists:seq(1, NumLayers)],
    
    % Classification head
    {ok, ClassificationHead} = ml_train_statem:create_linear_layer(TrainPid, #{
        input_dim => ModelDim,
        output_dim => NumClasses
    }),
    
    #{
        patch_embedding => PatchEmbedding,
        position_embeddings => PositionEmbeddings,
        cls_token => CLSToken,
        encoder_layers => EncoderLayers,
        classification_head => ClassificationHead,
        config => Config
    }.

vit_forward(TrainPid, ViTModel, Images) ->
    #{
        patch_embedding := PatchEmbedding,
        position_embeddings := PositionEmbeddings,
        cls_token := CLSToken,
        encoder_layers := EncoderLayers,
        classification_head := ClassificationHead,
        config := #{patch_size := PatchSize}
    } = ViTModel,
    
    % Convert images to patches
    {ok, Patches} = image_to_patches(Images, PatchSize),
    
    % Embed patches
    {ok, PatchEmbeds} = ml_train_statem:linear(TrainPid, PatchEmbedding, Patches),
    
    % Add CLS token
    BatchSize = get_batch_size(Images),
    {ok, ExpandedCLS} = synap_torch_nif:expand_tensor(CLSToken, [BatchSize, 1, -1]),
    {ok, EmbeddingsWithCLS} = synap_torch_nif:concat_tensors([ExpandedCLS, PatchEmbeds], 1),
    
    % Add position embeddings
    SeqLen = get_sequence_length(EmbeddingsWithCLS),
    Positions = lists:seq(0, SeqLen - 1),
    {ok, PosEmbeds} = ml_train_statem:lookup_embeddings(TrainPid, PositionEmbeddings, Positions),
    {ok, EncoderInput} = synap_torch_nif:tensor_add(EmbeddingsWithCLS, PosEmbeds),
    
    % Pass through encoder layers
    EncoderOutput = lists:foldl(fun(Layer, Input) ->
        {ok, Output} = encoder_block_forward(TrainPid, Layer, Input, undefined),
        Output
    end, EncoderInput, EncoderLayers),
    
    % Extract CLS token representation
    {ok, CLSRepresentation} = synap_torch_nif:select_tensor(EncoderOutput, 1, 0),
    
    % Classification
    {ok, Logits} = ml_train_statem:linear(TrainPid, ClassificationHead, CLSRepresentation),
    
    {ok, Logits}.
```

## Examples

See [Transformer Examples](../examples/transformers/) for complete implementations:
- BERT fine-tuning for sentiment analysis
- GPT text generation
- Vision Transformer for image classification
- Transformer for machine translation
- BERT for question answering
- Custom transformer architectures
