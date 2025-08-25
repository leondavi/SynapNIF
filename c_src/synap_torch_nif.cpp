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

#include <erl_nif.h>
#include <cstring>
#include <string>
#include <memory>

#ifdef USE_PYTORCH
#include <torch/torch.h>
#include <torch/script.h>
#endif

// Resource types for PyTorch objects
static ErlNifResourceType* TORCH_MODEL_RESOURCE = nullptr;
static ErlNifResourceType* TORCH_TENSOR_RESOURCE = nullptr;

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
     * Returns: {ok, ModelRef} | {error, Reason}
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

        try {
            // Create resource
            TorchModelResource* model_res = static_cast<TorchModelResource*>(
                enif_alloc_resource(TORCH_MODEL_RESOURCE, sizeof(TorchModelResource))
            );
            new (model_res) TorchModelResource();

            // Load the model
            model_res->model = std::make_shared<torch::jit::script::Module>(
                torch::jit::load(model_path)
            );
            model_res->is_loaded = true;

            // Create Erlang term
            ERL_NIF_TERM model_term = enif_make_resource(env, model_res);
            enif_release_resource(model_res);

            return make_ok(env, model_term);

        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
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
     * Args: ModelRef (resource), InputData (list)
     * Returns: {ok, OutputData} | {error, Reason}
     */
    static ERL_NIF_TERM predict_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_PYTORCH
        return make_error(env, "PyTorch support not compiled");
#else
        // Placeholder implementation
        return make_error(env, "Predict not implemented yet");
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
     * Function table - CRITICAL: Must match Erlang exports exactly!
     * This table MUST match the -export declarations in synap_torch_nif.erl
     */
    static ErlNifFunc nif_funcs[] = {
        {"load_model", 1, load_model_nif, 0},
        {"unload_model", 1, unload_model_nif, 0},
        {"get_model_info", 1, get_model_info_nif, 0},
        {"create_tensor", 2, create_tensor_nif, 0},
        {"tensor_shape", 1, tensor_shape_nif, 0},
        {"tensor_data", 1, tensor_data_nif, 0},
        {"forward", 2, forward_nif, 0},
        {"predict", 2, predict_nif, 0},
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
