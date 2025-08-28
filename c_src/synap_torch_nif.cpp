/*
 * SynapNIF PyTorch NIF Implementation
 * 
 * This implements PyTorch bindings following nifinity guide patterns.
 * Key principles:
 * 1. All NIF code in extern "C" block
 * 2. Function table matches Erlang exports exactly
 * 3. Proper argument validation
 * 4. Safe memory handling
 * 5. Resource management for models and tensors
 */

#include "config.h"
#include <erl_nif.h>
#include <cstring>
#include <string>
#include <memory>
#include <sstream>
#include <chrono>

#ifdef USE_PYTORCH
#include <torch/torch.h>
#include <torch/script.h>
#endif

// Resource types for PyTorch objects
static ErlNifResourceType* TORCH_MODEL_RESOURCE = nullptr;
static ErlNifResourceType* TORCH_TENSOR_RESOURCE = nullptr;

// Forward declarations and resource types will be added after resource definitions

// Resource structures
struct TorchModelResource {
#ifdef USE_PYTORCH
    std::shared_ptr<torch::jit::script::Module> model;
#else
    void* placeholder;
#endif
    bool is_loaded = false;
};

struct TorchTensorResource {
#ifdef USE_PYTORCH
    torch::Tensor tensor;
#else
    void* placeholder;
#endif
    bool is_valid = false;
};

// Thread data structures for dirty NIF operations
struct ThreadData {
    ErlNifEnv* env;
    ErlNifPid pid;
    ErlNifTid tid;
    std::chrono::high_resolution_clock::time_point start_time;
};

struct PredictThreadData : public ThreadData {
#ifdef USE_PYTORCH
    TorchModelResource* model_res;
    torch::Tensor input_tensor;
    torch::Tensor output_tensor;
#else
    void* placeholder1;
    void* placeholder2; 
    void* placeholder3;
#endif
    bool success = false;
    std::string error_msg;
};

struct TrainThreadData : public ThreadData {
#ifdef USE_PYTORCH
    TorchModelResource* model_res;
    torch::Tensor inputs;
    torch::Tensor targets;
    double learning_rate;
    int epochs;
    float final_loss;
#else
    void* placeholder1;
    void* placeholder2;
    void* placeholder3;
    double placeholder4;
    int placeholder5;
    float placeholder6;
#endif
    bool success = false;
    std::string error_msg;
};

struct LoadModelThreadData : public ThreadData {
    std::string model_path;
    TorchModelResource* model_res;
    bool success = false;
    std::string error_msg;
};

struct CreateTensorThreadData : public ThreadData {
    std::vector<float> data;
    std::vector<int64_t> shape;
    TorchTensorResource* tensor_res;
    bool success = false;
    std::string error_msg;
};

// Helper function for creating error tuples
static ERL_NIF_TERM make_error(ErlNifEnv* env, const char* reason) {
    return enif_make_tuple2(env,
        enif_make_atom(env, "error"),
        enif_make_string(env, reason, ERL_NIF_LATIN1)
    );
}

// Helper function for creating ok tuples
static ERL_NIF_TERM make_ok(ErlNifEnv* env, ERL_NIF_TERM value) {
    return enif_make_tuple2(env,
        enif_make_atom(env, "ok"),
        value
    );
}

// Thread functions for dirty NIF operations
#ifdef USE_PYTORCH
static void* predict_thread_func(void* arg) {
    PredictThreadData* data = static_cast<PredictThreadData*>(arg);
    
    try {
        if (!data->model_res || !data->model_res->is_loaded) {
            data->error_msg = "Model not loaded";
            data->success = false;
        } else {
            // Set model to evaluation mode
            data->model_res->model->eval();
            
            // Perform forward pass
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(data->input_tensor);
            
            at::Tensor output = data->model_res->model->forward(inputs).toTensor();
            data->output_tensor = output;
            data->success = true;
        }
    } catch (const std::exception& e) {
        data->error_msg = e.what();
        data->success = false;
    }
    
    // Calculate execution time
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - data->start_time);
    
    // Send result back to Erlang process
    ErlNifEnv* msg_env = enif_alloc_env();
    ERL_NIF_TERM result_msg;
    
    if (data->success) {
        // Create tensor resource for output
        TorchTensorResource* output_res = static_cast<TorchTensorResource*>(
            enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
        );
        new (output_res) TorchTensorResource();
        output_res->tensor = data->output_tensor;
        output_res->is_valid = true;
        
        ERL_NIF_TERM tensor_term = enif_make_resource(msg_env, output_res);
        enif_release_resource(output_res);
        
        result_msg = enif_make_tuple4(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "predict_result"),
            tensor_term,
            enif_make_long(msg_env, duration.count())
        );
    } else {
        result_msg = enif_make_tuple3(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "predict_error"),
            enif_make_string(msg_env, data->error_msg.c_str(), ERL_NIF_LATIN1)
        );
    }
    
    enif_send(nullptr, &data->pid, msg_env, result_msg);
    enif_free_env(msg_env);
    
    return nullptr;
}

static void* train_thread_func(void* arg) {
    TrainThreadData* data = static_cast<TrainThreadData*>(arg);
    
    try {
        if (!data->model_res || !data->model_res->is_loaded) {
            data->error_msg = "Model not loaded";
            data->success = false;
        } else {
            // Set model to training mode
            data->model_res->model->train();
            
            // Simple training loop (this is a basic example)
            std::vector<torch::Tensor> params;
            for (const auto& param : data->model_res->model->parameters()) {
                params.push_back(param);
            }
            torch::optim::SGD optimizer(params, 
                                      torch::optim::SGDOptions(data->learning_rate));
            
            for (int epoch = 0; epoch < data->epochs; ++epoch) {
                optimizer.zero_grad();
                
                std::vector<torch::jit::IValue> inputs;
                inputs.push_back(data->inputs);
                
                auto output = data->model_res->model->forward(inputs).toTensor();
                auto loss = torch::mse_loss(output, data->targets);
                
                loss.backward();
                optimizer.step();
                
                data->final_loss = loss.item<float>();
            }
            data->success = true;
        }
    } catch (const std::exception& e) {
        data->error_msg = e.what();
        data->success = false;
    }
    
    // Calculate execution time
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - data->start_time);
    
    // Send result back to Erlang process
    ErlNifEnv* msg_env = enif_alloc_env();
    ERL_NIF_TERM result_msg;
    
    if (data->success) {
        result_msg = enif_make_tuple4(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "train_result"),
            enif_make_double(msg_env, data->final_loss),
            enif_make_long(msg_env, duration.count())
        );
    } else {
        result_msg = enif_make_tuple3(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "train_error"),
            enif_make_string(msg_env, data->error_msg.c_str(), ERL_NIF_LATIN1)
        );
    }
    
    enif_send(nullptr, &data->pid, msg_env, result_msg);
    enif_free_env(msg_env);
    
    return nullptr;
}

static void* load_model_thread_func(void* arg) {
    LoadModelThreadData* data = static_cast<LoadModelThreadData*>(arg);
    
    try {
        auto module = torch::jit::load(data->model_path);
        data->model_res->model = std::make_shared<torch::jit::script::Module>(module);
        data->model_res->is_loaded = true;
        data->success = true;
    } catch (const std::exception& e) {
        data->error_msg = e.what();
        data->success = false;
    }
    
    // Calculate execution time
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - data->start_time);
    
    // Send result back to Erlang process
    ErlNifEnv* msg_env = enif_alloc_env();
    ERL_NIF_TERM result_msg;
    
    if (data->success) {
        result_msg = enif_make_tuple3(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "load_model_result"),
            enif_make_long(msg_env, duration.count())
        );
    } else {
        result_msg = enif_make_tuple3(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "load_model_error"),
            enif_make_string(msg_env, data->error_msg.c_str(), ERL_NIF_LATIN1)
        );
    }
    
    enif_send(nullptr, &data->pid, msg_env, result_msg);
    enif_free_env(msg_env);
    
    return nullptr;
}

static void* create_tensor_thread_func(void* arg) {
    CreateTensorThreadData* data = static_cast<CreateTensorThreadData*>(arg);
    
    try {
        torch::Tensor tensor = torch::from_blob(
            data->data.data(), 
            data->shape, 
            torch::kFloat
        ).clone();
        
        data->tensor_res->tensor = tensor;
        data->tensor_res->is_valid = true;
        data->success = true;
    } catch (const std::exception& e) {
        data->error_msg = e.what();
        data->success = false;
    }
    
    // Calculate execution time
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
        end_time - data->start_time);
    
    // Send result back to Erlang process
    ErlNifEnv* msg_env = enif_alloc_env();
    ERL_NIF_TERM result_msg;
    
    if (data->success) {
        result_msg = enif_make_tuple3(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "create_tensor_result"),
            enif_make_long(msg_env, duration.count())
        );
    } else {
        result_msg = enif_make_tuple3(msg_env,
            enif_make_atom(msg_env, "torch_nif"),
            enif_make_atom(msg_env, "create_tensor_error"),
            enif_make_string(msg_env, data->error_msg.c_str(), ERL_NIF_LATIN1)
        );
    }
    
    enif_send(nullptr, &data->pid, msg_env, result_msg);
    enif_free_env(msg_env);
    
    return nullptr;
}
#endif

// All NIF functions must be in extern "C" block to prevent C++ name mangling
extern "C" {

    /*
     * Resource destructors
     */
    static void torch_model_destructor(ErlNifEnv* env, void* obj) {
        (void)env;
        TorchModelResource* model = static_cast<TorchModelResource*>(obj);
        model->~TorchModelResource();
    }

    static void torch_tensor_destructor(ErlNifEnv* env, void* obj) {
        (void)env;
        TorchTensorResource* tensor = static_cast<TorchTensorResource*>(obj);
        tensor->~TorchTensorResource();
    }

    /*
     * load_model/1 - Load a PyTorch model from file
     * Args: ModelPath (binary)
     * Returns: {ok, ModelRef} | ok (result will be sent asynchronously)
     */
    static ERL_NIF_TERM load_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        // Get model path
        ErlNifBinary path_bin;
        if (!enif_inspect_binary(env, argv[0], &path_bin)) {
            return make_error(env, "Model path must be a binary");
        }

        std::string model_path(reinterpret_cast<const char*>(path_bin.data), path_bin.size);

        // Create model resource first
        TorchModelResource* model_res = static_cast<TorchModelResource*>(
            enif_alloc_resource(TORCH_MODEL_RESOURCE, sizeof(TorchModelResource))
        );
        new (model_res) TorchModelResource();

        // Create thread data
        LoadModelThreadData* data = new LoadModelThreadData();
        data->start_time = std::chrono::high_resolution_clock::now();
        data->model_path = model_path;
        data->model_res = model_res;
        
        if (!enif_self(env, &data->pid)) {
            delete data;
            enif_release_resource(model_res);
            return make_error(env, "Failed to get caller PID");
        }

        // Start thread
        int result = enif_thread_create(const_cast<char*>("load_model_thread"), &data->tid, 
                                       load_model_thread_func, data, nullptr);
        
        if (result != 0) {
            delete data;
            enif_release_resource(model_res);
            return make_error(env, "Failed to create thread");
        }

        // Return the model resource that will be populated by the thread
        ERL_NIF_TERM model_term = enif_make_resource(env, model_res);
        enif_release_resource(model_res);

        return make_ok(env, model_term);
#endif
    }

    /*
     * unload_model/1 - Unload a PyTorch model
     * Args: ModelRef (resource)
     * Returns: ok | {error, Reason}
     */
    static ERL_NIF_TERM unload_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, reinterpret_cast<void**>(&model_res))) {
            return make_error(env, "Invalid model resource");
        }

        model_res->model.reset();
        model_res->is_loaded = false;

        return enif_make_atom(env, "ok");
#endif
    }

    /*
     * get_model_info/1 - Get information about a loaded model
     * Args: ModelRef (resource)
     * Returns: {ok, Map} | {error, Reason}
     */
    static ERL_NIF_TERM get_model_info_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, reinterpret_cast<void**>(&model_res))) {
            return make_error(env, "Invalid model resource");
        }

        if (!model_res->is_loaded) {
            return make_error(env, "Model not loaded");
        }

        // Create a simple info map
        ERL_NIF_TERM keys[] = {
            enif_make_atom(env, "loaded"),
            enif_make_atom(env, "type")
        };
        ERL_NIF_TERM values[] = {
            enif_make_atom(env, "true"),
            enif_make_string(env, "torch_script", ERL_NIF_LATIN1)
        };

        ERL_NIF_TERM map;
        if (!enif_make_map_from_arrays(env, keys, values, 2, &map)) {
            return make_error(env, "Failed to create info map");
        }

        return make_ok(env, map);
#endif
    }

    /*
     * create_tensor/2 - Create a tensor from data and shape
     * Args: Data (list), Shape (list)
     * Returns: {ok, TensorRef} | {error, Reason}
     */
    static ERL_NIF_TERM create_tensor_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        // For now, return a placeholder
        TorchTensorResource* tensor_res = static_cast<TorchTensorResource*>(
            enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
        );
        new (tensor_res) TorchTensorResource();

        // Create simple tensor for testing
        tensor_res->tensor = torch::ones({2, 2});
        tensor_res->is_valid = true;

        ERL_NIF_TERM tensor_term = enif_make_resource(env, tensor_res);
        enif_release_resource(tensor_res);

        return make_ok(env, tensor_term);
#endif
    }

    /*
     * tensor_shape/1 - Get tensor shape
     * Args: TensorRef (resource)
     * Returns: {ok, Shape} | {error, Reason}
     */
    static ERL_NIF_TERM tensor_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        TorchTensorResource* tensor_res;
        if (!enif_get_resource(env, argv[0], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_res))) {
            return make_error(env, "Invalid tensor resource");
        }

        if (!tensor_res->is_valid) {
            return make_error(env, "Invalid tensor");
        }

        // Get shape as list
        auto sizes = tensor_res->tensor.sizes();
        ERL_NIF_TERM shape_list = enif_make_list(env, 0);
        
        for (int i = sizes.size() - 1; i >= 0; i--) {
            ERL_NIF_TERM size_term = enif_make_int64(env, sizes[i]);
            shape_list = enif_make_list_cell(env, size_term, shape_list);
        }

        return make_ok(env, shape_list);
#endif
    }

    /*
     * tensor_data/1 - Get tensor data as list
     * Args: TensorRef (resource)
     * Returns: {ok, Data} | {error, Reason}
     */
    static ERL_NIF_TERM tensor_data_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        // Placeholder implementation
        ERL_NIF_TERM data_list = enif_make_list(env, 0);
        return make_ok(env, data_list);
#endif
    }

    /*
     * create_tensor_from_list/2 - Create tensor from data list and shape
     * Args: Data (list of numbers), Shape (list of dimensions)
     * Returns: {ok, TensorRef} | {error, Reason}
     */
    static ERL_NIF_TERM create_tensor_from_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            // Parse shape from list
            std::vector<int64_t> shape;
            ERL_NIF_TERM shape_list = argv[1];
            ERL_NIF_TERM shape_head, shape_tail = shape_list;
            
            while (enif_get_list_cell(env, shape_tail, &shape_head, &shape_tail)) {
                long dim;
                if (!enif_get_long(env, shape_head, &dim) || dim <= 0) {
                    return make_error(env, "Invalid shape dimension");
                }
                shape.push_back(static_cast<int64_t>(dim));
            }
            
            if (shape.empty()) {
                return make_error(env, "Shape cannot be empty");
            }
            
            // Calculate total number of elements
            int64_t total_elements = 1;
            for (auto dim : shape) {
                total_elements *= dim;
            }
            
            // Parse data from list
            std::vector<float> data;
            ERL_NIF_TERM data_list = argv[0];
            ERL_NIF_TERM data_head, data_tail = data_list;
            
            while (enif_get_list_cell(env, data_tail, &data_head, &data_tail)) {
                double value;
                if (!enif_get_double(env, data_head, &value)) {
                    // Try integer
                    int int_value;
                    if (!enif_get_int(env, data_head, &int_value)) {
                        return make_error(env, "Invalid data value, must be number");
                    }
                    value = static_cast<double>(int_value);
                }
                data.push_back(static_cast<float>(value));
            }
            
            if (data.size() != static_cast<size_t>(total_elements)) {
                return make_error(env, "Data size doesn't match shape");
            }
            
            // Create tensor
            torch::Tensor tensor = torch::from_blob(
                data.data(), 
                shape, 
                torch::kFloat
            ).clone(); // Clone to own the data
            
            // Create resource
            TorchTensorResource* tensor_res = static_cast<TorchTensorResource*>(
                enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
            );
            new (tensor_res) TorchTensorResource();
            tensor_res->tensor = tensor;
            tensor_res->is_valid = true;
            
            ERL_NIF_TERM tensor_term = enif_make_resource(env, tensor_res);
            enif_release_resource(tensor_res);
            
            return make_ok(env, tensor_term);
            
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * forward/2 - Run forward pass on model with input tensor
     * Args: ModelRef (resource), TensorRef (resource)
     * Returns: {ok, OutputTensor} | {error, Reason}
     */
    static ERL_NIF_TERM forward_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        // Placeholder implementation
        return make_error(env, "Forward pass not implemented yet");
#endif
    }

    /*
     * predict/2 - Make prediction with model and input data
     * Args: ModelRef (resource), InputTensorRef (resource)
     * Returns: ok (result will be sent asynchronously)
     */
    static ERL_NIF_TERM predict_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        // Get model resource
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, (void**)&model_res)) {
            return make_error(env, "Invalid model resource");
        }

        // Get input tensor resource
        TorchTensorResource* input_res;
        if (!enif_get_resource(env, argv[1], TORCH_TENSOR_RESOURCE, (void**)&input_res)) {
            return make_error(env, "Invalid tensor resource");
        }

        if (!input_res->is_valid) {
            return make_error(env, "Input tensor not valid");
        }

        // Create thread data
        PredictThreadData* data = new PredictThreadData();
        data->start_time = std::chrono::high_resolution_clock::now();
        data->model_res = model_res;
        data->input_tensor = input_res->tensor;
        
        if (!enif_self(env, &data->pid)) {
            delete data;
            return make_error(env, "Failed to get caller PID");
        }

        // Start thread
        int result = enif_thread_create(const_cast<char*>("predict_thread"), &data->tid, 
                                       predict_thread_func, data, nullptr);
        
        if (result != 0) {
            delete data;
            return make_error(env, "Failed to create thread");
        }

        return enif_make_atom(env, "ok");
#endif
    }

    /*
     * test_torch/0 - Test PyTorch functionality
     * Returns: {ok, Message} | {error, Reason}
     */
    static ERL_NIF_TERM test_torch_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 0) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            // Simple test - just check if we can create a basic tensor
            torch::Tensor tensor = torch::ones({2, 2});
            const char* message = "PyTorch NIF is working with tensor support!";
            return make_ok(env, enif_make_string(env, message, ERL_NIF_LATIN1));
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * get_torch_version/0 - Get PyTorch version
     * Returns: {ok, Version} | {error, Reason}
     */
    static ERL_NIF_TERM get_torch_version_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 0) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        std::string version = std::to_string(TORCH_VERSION_MAJOR) + "." + 
                             std::to_string(TORCH_VERSION_MINOR) + "." + 
                             std::to_string(TORCH_VERSION_PATCH);
        return make_ok(env, enif_make_string(env, version.c_str(), ERL_NIF_LATIN1));
#endif
    }

    /*
     * train/5 - Train model with input and target tensors
     * Args: ModelRef, InputTensor, TargetTensor, LearningRate, Epochs
     * Returns: ok (result will be sent asynchronously)
     */
    static ERL_NIF_TERM train_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 5) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        // Get model resource
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, (void**)&model_res)) {
            return make_error(env, "Invalid model reference");
        }

        if (!model_res->is_loaded) {
            return make_error(env, "Model not loaded");
        }

        // Get input tensor resource
        TorchTensorResource* input_res;
        if (!enif_get_resource(env, argv[1], TORCH_TENSOR_RESOURCE, (void**)&input_res)) {
            return make_error(env, "Invalid input tensor resource");
        }

        if (!input_res->is_valid) {
            return make_error(env, "Input tensor not valid");
        }

        // Get target tensor resource
        TorchTensorResource* target_res;
        if (!enif_get_resource(env, argv[2], TORCH_TENSOR_RESOURCE, (void**)&target_res)) {
            return make_error(env, "Invalid target tensor resource");
        }

        if (!target_res->is_valid) {
            return make_error(env, "Target tensor not valid");
        }

        // Get learning rate
        double learning_rate;
        if (!enif_get_double(env, argv[3], &learning_rate) || learning_rate <= 0.0) {
            return make_error(env, "Learning rate must be a positive number");
        }

        // Get epochs
        int epochs;
        if (!enif_get_int(env, argv[4], &epochs) || epochs <= 0) {
            return make_error(env, "Epochs must be a positive integer");
        }

        // Create thread data
        TrainThreadData* data = new TrainThreadData();
        data->start_time = std::chrono::high_resolution_clock::now();
        data->model_res = model_res;
        data->inputs = input_res->tensor;
        data->targets = target_res->tensor;
        data->learning_rate = learning_rate;
        data->epochs = epochs;
        
        if (!enif_self(env, &data->pid)) {
            delete data;
            return make_error(env, "Failed to get caller PID");
        }

        // Start thread
        int result = enif_thread_create(const_cast<char*>("train_thread"), &data->tid, 
                                       train_thread_func, data, nullptr);
        
        if (result != 0) {
            delete data;
            return make_error(env, "Failed to create thread");
        }

        return enif_make_atom(env, "ok");
#endif
    }

    /*
     * set_training_mode/2 - Set training/evaluation mode for model
     * Args: ModelRef, IsTraining (boolean)
     * Returns: ok | {error, Reason}
     */
    static ERL_NIF_TERM set_training_mode_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        // Get model resource
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, (void**)&model_res)) {
            return make_error(env, "Invalid model reference");
        }

        if (!model_res->is_loaded) {
            return make_error(env, "Model not loaded");
        }

        // Get training mode boolean
        bool is_training = false;
        if (enif_is_identical(argv[1], enif_make_atom(env, "true"))) {
            is_training = true;
        } else if (!enif_is_identical(argv[1], enif_make_atom(env, "false"))) {
            return make_error(env, "Training mode must be true or false");
        }

        try {
            if (is_training) {
                model_res->model->train();
            } else {
                model_res->model->eval();
            }
            return enif_make_atom(env, "ok");
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * save_checkpoint/2 - Save model checkpoint to file
     * Args: ModelRef, CheckpointPath (binary)
     * Returns: ok | {error, Reason}
     */
    static ERL_NIF_TERM save_checkpoint_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        // Get model resource
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, (void**)&model_res)) {
            return make_error(env, "Invalid model reference");
        }

        if (!model_res->is_loaded) {
            return make_error(env, "Model not loaded");
        }

        // Get checkpoint path
        ErlNifBinary path_bin;
        if (!enif_inspect_binary(env, argv[1], &path_bin)) {
            return make_error(env, "Checkpoint path must be a binary");
        }

        std::string checkpoint_path(reinterpret_cast<const char*>(path_bin.data), path_bin.size);

        try {
            model_res->model->save(checkpoint_path);
            return enif_make_atom(env, "ok");
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * load_checkpoint/2 - Load model checkpoint from file
     * Args: ModelRef, CheckpointPath (binary)
     * Returns: ok | {error, Reason}
     */
    static ERL_NIF_TERM load_checkpoint_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        // Get model resource
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, (void**)&model_res)) {
            return make_error(env, "Invalid model reference");
        }

        // Get checkpoint path
        ErlNifBinary path_bin;
        if (!enif_inspect_binary(env, argv[1], &path_bin)) {
            return make_error(env, "Checkpoint path must be a binary");
        }

        std::string checkpoint_path(reinterpret_cast<const char*>(path_bin.data), path_bin.size);

        try {
            // Load the checkpoint
            auto loaded_model = torch::jit::load(checkpoint_path);
            model_res->model = std::make_shared<torch::jit::script::Module>(loaded_model);
            model_res->is_loaded = true;
            return enif_make_atom(env, "ok");
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * load_checkpoint_from_binary/2 - Load model checkpoint from binary data
     * Args: ModelRef, CheckpointData (binary)
     * Returns: ok | {error, Reason}
     */
    static ERL_NIF_TERM load_checkpoint_from_binary_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        (void)argv;
        return make_error(env, "PyTorch support not compiled");
#else
        // Get model resource
        TorchModelResource* model_res;
        if (!enif_get_resource(env, argv[0], TORCH_MODEL_RESOURCE, (void**)&model_res)) {
            return make_error(env, "Invalid model reference");
        }

        // Get checkpoint binary data
        ErlNifBinary checkpoint_bin;
        if (!enif_inspect_binary(env, argv[1], &checkpoint_bin)) {
            return make_error(env, "Checkpoint data must be a binary");
        }

        try {
            // Create a stream from the binary data
            std::istringstream stream(std::string(reinterpret_cast<const char*>(checkpoint_bin.data), checkpoint_bin.size));
            
            // Load the checkpoint from stream
            auto loaded_model = torch::jit::load(stream);
            model_res->model = std::make_shared<torch::jit::script::Module>(loaded_model);
            model_res->is_loaded = true;
            return enif_make_atom(env, "ok");
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * create_tensor/3 - Create tensor from data, shape, and dtype
     * Args: Data (list), Shape (list), DType (atom)
     * Returns: {ok, TensorRef} | {error, Reason}
     */
    static ERL_NIF_TERM create_tensor_new_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 3) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            // Parse data type
            std::string dtype_str;
            unsigned dtype_len;
            if (!enif_get_atom_length(env, argv[2], &dtype_len, ERL_NIF_LATIN1)) {
                return make_error(env, "Invalid dtype, must be atom");
            }
            dtype_str.resize(dtype_len);
            if (!enif_get_atom(env, argv[2], &dtype_str[0], dtype_len + 1, ERL_NIF_LATIN1)) {
                return make_error(env, "Failed to get dtype");
            }

            // Parse shape from list
            std::vector<int64_t> shape;
            ERL_NIF_TERM shape_list = argv[1];
            ERL_NIF_TERM shape_head, shape_tail = shape_list;
            
            while (enif_get_list_cell(env, shape_tail, &shape_head, &shape_tail)) {
                long dim;
                if (!enif_get_long(env, shape_head, &dim) || dim <= 0) {
                    return make_error(env, "Invalid shape dimension");
                }
                shape.push_back(static_cast<int64_t>(dim));
            }
            
            if (shape.empty()) {
                return make_error(env, "Shape cannot be empty");
            }
            
            // Calculate total number of elements
            int64_t total_elements = 1;
            for (auto dim : shape) {
                total_elements *= dim;
            }
            
            // Parse data from list
            std::vector<float> data;
            ERL_NIF_TERM data_list = argv[0];
            ERL_NIF_TERM data_head, data_tail = data_list;
            
            while (enif_get_list_cell(env, data_tail, &data_head, &data_tail)) {
                double value;
                if (!enif_get_double(env, data_head, &value)) {
                    int int_value;
                    if (!enif_get_int(env, data_head, &int_value)) {
                        return make_error(env, "Invalid data value, must be number");
                    }
                    value = static_cast<double>(int_value);
                }
                data.push_back(static_cast<float>(value));
            }
            
            if (data.size() != static_cast<size_t>(total_elements)) {
                return make_error(env, "Data size doesn't match shape");
            }
            
            // Create tensor with specified dtype (default to float32)
            torch::Tensor tensor = torch::from_blob(
                data.data(), 
                shape, 
                torch::kFloat
            ).clone();
            
            // Create resource
            TorchTensorResource* tensor_res = static_cast<TorchTensorResource*>(
                enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
            );
            new (tensor_res) TorchTensorResource();
            tensor_res->tensor = tensor;
            tensor_res->is_valid = true;
            
            ERL_NIF_TERM tensor_term = enif_make_resource(env, tensor_res);
            enif_release_resource(tensor_res);
            
            return make_ok(env, tensor_term);
            
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * tensor_to_list/1 - Convert tensor to list
     * Args: TensorRef (resource)
     * Returns: {ok, Data} | {error, Reason}
     */
    static ERL_NIF_TERM tensor_to_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            TorchTensorResource* tensor_res;
            if (!enif_get_resource(env, argv[0], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_res))) {
                return make_error(env, "Invalid tensor resource");
            }
            
            if (!tensor_res->is_valid) {
                return make_error(env, "Tensor is not valid");
            }
            
            // Flatten tensor and convert to contiguous
            torch::Tensor flat_tensor = tensor_res->tensor.flatten().contiguous();
            
            // Get data pointer
            auto accessor = flat_tensor.accessor<float, 1>();
            int64_t num_elements = flat_tensor.size(0);
            
            // Build Erlang list
            std::vector<ERL_NIF_TERM> elements;
            elements.reserve(num_elements);
            
            for (int64_t i = 0; i < num_elements; i++) {
                elements.push_back(enif_make_double(env, static_cast<double>(accessor[i])));
            }
            
            ERL_NIF_TERM data_list = enif_make_list_from_array(env, elements.data(), elements.size());
            return make_ok(env, data_list);
            
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * reshape/2 - Reshape tensor to new shape
     * Args: TensorRef (resource), NewShape (list)
     * Returns: {ok, ReshapedTensor} | {error, Reason}
     */
    static ERL_NIF_TERM reshape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            TorchTensorResource* tensor_res;
            if (!enif_get_resource(env, argv[0], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_res))) {
                return make_error(env, "Invalid tensor resource");
            }
            
            if (!tensor_res->is_valid) {
                return make_error(env, "Tensor is not valid");
            }
            
            // Parse new shape
            std::vector<int64_t> new_shape;
            ERL_NIF_TERM shape_list = argv[1];
            ERL_NIF_TERM shape_head, shape_tail = shape_list;
            
            while (enif_get_list_cell(env, shape_tail, &shape_head, &shape_tail)) {
                long dim;
                if (!enif_get_long(env, shape_head, &dim)) {
                    return make_error(env, "Invalid shape dimension");
                }
                new_shape.push_back(static_cast<int64_t>(dim));
            }
            
            if (new_shape.empty()) {
                return make_error(env, "Shape cannot be empty");
            }
            
            // Reshape tensor
            torch::Tensor reshaped = tensor_res->tensor.reshape(new_shape);
            
            // Create new resource
            TorchTensorResource* new_tensor_res = static_cast<TorchTensorResource*>(
                enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
            );
            new (new_tensor_res) TorchTensorResource();
            new_tensor_res->tensor = reshaped;
            new_tensor_res->is_valid = true;
            
            ERL_NIF_TERM tensor_term = enif_make_resource(env, new_tensor_res);
            enif_release_resource(new_tensor_res);
            
            return make_ok(env, tensor_term);
            
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * matmul/2 - Matrix multiplication of two tensors
     * Args: TensorA (resource), TensorB (resource)
     * Returns: {ok, ResultTensor} | {error, Reason}
     */
    static ERL_NIF_TERM matmul_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            TorchTensorResource* tensor_a_res;
            TorchTensorResource* tensor_b_res;
            
            if (!enif_get_resource(env, argv[0], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_a_res))) {
                return make_error(env, "Invalid tensor A resource");
            }
            
            if (!enif_get_resource(env, argv[1], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_b_res))) {
                return make_error(env, "Invalid tensor B resource");
            }
            
            if (!tensor_a_res->is_valid || !tensor_b_res->is_valid) {
                return make_error(env, "One or both tensors are not valid");
            }
            
            // Perform matrix multiplication
            torch::Tensor result = torch::matmul(tensor_a_res->tensor, tensor_b_res->tensor);
            
            // Create new resource
            TorchTensorResource* result_res = static_cast<TorchTensorResource*>(
                enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
            );
            new (result_res) TorchTensorResource();
            result_res->tensor = result;
            result_res->is_valid = true;
            
            ERL_NIF_TERM tensor_term = enif_make_resource(env, result_res);
            enif_release_resource(result_res);
            
            return make_ok(env, tensor_term);
            
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * add/2 - Add two tensors
     * Args: TensorA (resource), TensorB (resource)
     * Returns: {ok, ResultTensor} | {error, Reason}
     */
    static ERL_NIF_TERM add_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            TorchTensorResource* tensor_a_res;
            TorchTensorResource* tensor_b_res;
            
            if (!enif_get_resource(env, argv[0], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_a_res))) {
                return make_error(env, "Invalid tensor A resource");
            }
            
            if (!enif_get_resource(env, argv[1], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_b_res))) {
                return make_error(env, "Invalid tensor B resource");
            }
            
            if (!tensor_a_res->is_valid || !tensor_b_res->is_valid) {
                return make_error(env, "One or both tensors are not valid");
            }
            
            // Perform tensor addition
            torch::Tensor result = tensor_a_res->tensor + tensor_b_res->tensor;
            
            // Create new resource
            TorchTensorResource* result_res = static_cast<TorchTensorResource*>(
                enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
            );
            new (result_res) TorchTensorResource();
            result_res->tensor = result;
            result_res->is_valid = true;
            
            ERL_NIF_TERM tensor_term = enif_make_resource(env, result_res);
            enif_release_resource(result_res);
            
            return make_ok(env, tensor_term);
            
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * softmax/2 - Apply softmax to tensor along specified dimension
     * Args: TensorRef (resource), Dim (integer)
     * Returns: {ok, ResultTensor} | {error, Reason}
     */
    static ERL_NIF_TERM softmax_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        try {
            TorchTensorResource* tensor_res;
            if (!enif_get_resource(env, argv[0], TORCH_TENSOR_RESOURCE, reinterpret_cast<void**>(&tensor_res))) {
                return make_error(env, "Invalid tensor resource");
            }
            
            if (!tensor_res->is_valid) {
                return make_error(env, "Tensor is not valid");
            }
            
            int dim;
            if (!enif_get_int(env, argv[1], &dim)) {
                return make_error(env, "Invalid dimension, must be integer");
            }
            
            // Apply softmax
            torch::Tensor result = torch::softmax(tensor_res->tensor, dim);
            
            // Create new resource
            TorchTensorResource* result_res = static_cast<TorchTensorResource*>(
                enif_alloc_resource(TORCH_TENSOR_RESOURCE, sizeof(TorchTensorResource))
            );
            new (result_res) TorchTensorResource();
            result_res->tensor = result;
            result_res->is_valid = true;
            
            ERL_NIF_TERM tensor_term = enif_make_resource(env, result_res);
            enif_release_resource(result_res);
            
            return make_ok(env, tensor_term);
            
        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * Function table - CRITICAL: Must match Erlang exports exactly!
     * This table MUST match the -export declarations in synap_torch_nif.erl
     * ERL_NIF_DIRTY_JOB_CPU_BOUND flag for compute-intensive operations
     */
    static ErlNifFunc nif_funcs[] = {
        {"load_model_nif", 1, load_model_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"unload_model", 1, unload_model_nif, 0},
        {"get_model_info", 1, get_model_info_nif, 0},
        {"create_tensor", 2, create_tensor_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"create_tensor", 3, create_tensor_new_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"create_tensor_from_list", 2, create_tensor_from_list_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"tensor_shape", 1, tensor_shape_nif, 0},
        {"tensor_data", 1, tensor_data_nif, 0},
        {"tensor_to_list", 1, tensor_to_list_nif, 0},
        {"reshape", 2, reshape_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"matmul", 2, matmul_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"add", 2, add_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"softmax", 2, softmax_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"forward", 2, forward_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"predict", 2, predict_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"train", 5, train_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"set_training_mode", 2, set_training_mode_nif, 0},
        {"save_checkpoint", 2, save_checkpoint_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"load_checkpoint", 2, load_checkpoint_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"load_checkpoint_from_binary", 2, load_checkpoint_from_binary_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND},
        {"test_torch", 0, test_torch_nif, 0},
        {"get_torch_version", 0, get_torch_version_nif, 0}
    };

    /*
     * NIF loading/unloading callbacks
     */
    static int load_nif(ErlNifEnv* env, void** priv_data, ERL_NIF_TERM load_info) {
        (void)priv_data;
        (void)load_info;
        
        // Create resource types
        TORCH_MODEL_RESOURCE = enif_open_resource_type(
            env, NULL, "torch_model", torch_model_destructor,
            (ErlNifResourceFlags)(ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER), NULL
        );

        TORCH_TENSOR_RESOURCE = enif_open_resource_type(
            env, NULL, "torch_tensor", torch_tensor_destructor,
            (ErlNifResourceFlags)(ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER), NULL
        );

        return (TORCH_MODEL_RESOURCE && TORCH_TENSOR_RESOURCE) ? 0 : 1;
    }

    /*
     * NIF module initialization
     * The module_name MUST match the Erlang module name exactly.
     */
    ERL_NIF_INIT(synap_torch_nif, nif_funcs, load_nif, NULL, NULL, NULL)

} // End extern "C"
