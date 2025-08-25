#include "synapnif_common.h"
#include "torch_nif.h"
#include "onnx_nif.h"

// Global resource types
ErlNifResourceType* MODEL_RESOURCE_TYPE = nullptr;
ErlNifResourceType* TENSOR_RESOURCE_TYPE = nullptr;

// Atoms
static ERL_NIF_TERM ATOM_OK;
static ERL_NIF_TERM ATOM_ERROR;
static ERL_NIF_TERM ATOM_TORCH;
static ERL_NIF_TERM ATOM_ONNX;

MLBackend atom_to_backend(ERL_NIF_TERM atom) {
    if (enif_is_identical(atom, ATOM_TORCH)) {
        return MLBackend::TORCH;
    } else if (enif_is_identical(atom, ATOM_ONNX)) {
        return MLBackend::ONNX;
    }
    return MLBackend::TORCH; // default
}

ERL_NIF_TERM backend_to_atom(ErlNifEnv* env, MLBackend backend) {
    switch (backend) {
        case MLBackend::TORCH:
            return ATOM_TORCH;
        case MLBackend::ONNX:
            return ATOM_ONNX;
        default:
            return ATOM_TORCH;
    }
}

ERL_NIF_TERM make_error(ErlNifEnv* env, const char* reason) {
    return enif_make_tuple2(env, ATOM_ERROR, enif_make_string(env, reason, ERL_NIF_LATIN1));
}

ERL_NIF_TERM make_ok(ErlNifEnv* env, ERL_NIF_TERM value) {
    return enif_make_tuple2(env, ATOM_OK, value);
}

ERL_NIF_TERM make_ok(ErlNifEnv* env) {
    return ATOM_OK;
}

// Resource destructors
static void model_resource_destructor(ErlNifEnv* env, void* obj) {
    ModelResource* resource = static_cast<ModelResource*>(obj);
    resource->~ModelResource();
}

static void tensor_resource_destructor(ErlNifEnv* env, void* obj) {
    TensorResource* resource = static_cast<TensorResource*>(obj);
    resource->~TensorResource();
}

// NIF Functions
ERL_NIF_TERM create_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    
    MLBackend backend = atom_to_backend(argv[0]);
    
    ModelResource* resource = static_cast<ModelResource*>(
        enif_alloc_resource(MODEL_RESOURCE_TYPE, sizeof(ModelResource))
    );
    
    new(resource) ModelResource(backend);
    
    try {
        switch (backend) {
            case MLBackend::TORCH:
                resource->model = std::make_unique<TorchModel>();
                break;
            case MLBackend::ONNX:
                resource->model = std::make_unique<ONNXModel>();
                break;
        }
    } catch (const std::exception& e) {
        enif_release_resource(resource);
        return make_error(env, e.what());
    }
    
    ERL_NIF_TERM result = enif_make_resource(env, resource);
    enif_release_resource(resource);
    
    return make_ok(env, result);
}

ERL_NIF_TERM load_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    
    ModelResource* resource;
    if (!enif_get_resource(env, argv[0], MODEL_RESOURCE_TYPE, (void**)&resource)) {
        return enif_make_badarg(env);
    }
    
    char path[1024];
    if (!enif_get_string(env, argv[1], path, sizeof(path), ERL_NIF_LATIN1)) {
        return enif_make_badarg(env);
    }
    
    try {
        if (resource->model->load_model(std::string(path))) {
            resource->is_loaded = true;
            resource->model_path = std::string(path);
            return make_ok(env);
        } else {
            return make_error(env, "Failed to load model");
        }
    } catch (const std::exception& e) {
        return make_error(env, e.what());
    }
}

ERL_NIF_TERM predict_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    
    ModelResource* model_resource;
    if (!enif_get_resource(env, argv[0], MODEL_RESOURCE_TYPE, (void**)&model_resource)) {
        return enif_make_badarg(env);
    }
    
    if (!model_resource->is_loaded) {
        return make_error(env, "Model not loaded");
    }
    
    // Parse input tensor list
    unsigned int list_length;
    if (!enif_get_list_length(env, argv[1], &list_length)) {
        return enif_make_badarg(env);
    }
    
    std::vector<void*> inputs;
    ERL_NIF_TERM head, tail = argv[1];
    
    for (unsigned int i = 0; i < list_length; i++) {
        if (!enif_get_list_cell(env, tail, &head, &tail)) {
            return enif_make_badarg(env);
        }
        
        TensorResource* tensor_resource;
        if (!enif_get_resource(env, head, TENSOR_RESOURCE_TYPE, (void**)&tensor_resource)) {
            return enif_make_badarg(env);
        }
        
        // Check backend compatibility
        if (tensor_resource->backend != model_resource->backend) {
            return make_error(env, "Tensor backend mismatch with model backend");
        }
        
        inputs.push_back(tensor_resource->tensor.get());
    }
    
    try {
        std::vector<void*> outputs;
        if (model_resource->model->predict(inputs, outputs)) {
            // Convert outputs to Erlang terms
            ERL_NIF_TERM output_list = enif_make_list(env, 0);
            for (auto it = outputs.rbegin(); it != outputs.rend(); ++it) {
                // Create tensor resource for output
                TensorResource* output_resource = static_cast<TensorResource*>(
                    enif_alloc_resource(TENSOR_RESOURCE_TYPE, sizeof(TensorResource))
                );
                new(output_resource) TensorResource(model_resource->backend);
                
                // This is a simplified approach - in real implementation,
                // you'd need to properly wrap the output tensors
                ERL_NIF_TERM output_term = enif_make_resource(env, output_resource);
                enif_release_resource(output_resource);
                
                output_list = enif_make_list_cell(env, output_term, output_list);
            }
            return make_ok(env, output_list);
        } else {
            return make_error(env, "Prediction failed");
        }
    } catch (const std::exception& e) {
        return make_error(env, e.what());
    }
}

ERL_NIF_TERM create_tensor_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    
    MLBackend backend = atom_to_backend(argv[0]);
    
    // Parse shape list
    unsigned int list_length;
    if (!enif_get_list_length(env, argv[1], &list_length)) {
        return enif_make_badarg(env);
    }
    
    std::vector<int64_t> shape;
    ERL_NIF_TERM head, tail = argv[1];
    
    for (unsigned int i = 0; i < list_length; i++) {
        if (!enif_get_list_cell(env, tail, &head, &tail)) {
            return enif_make_badarg(env);
        }
        
        long dim;
        if (!enif_get_long(env, head, &dim)) {
            return enif_make_badarg(env);
        }
        shape.push_back(static_cast<int64_t>(dim));
    }
    
    TensorResource* resource = static_cast<TensorResource*>(
        enif_alloc_resource(TENSOR_RESOURCE_TYPE, sizeof(TensorResource))
    );
    
    new(resource) TensorResource(backend);
    
    try {
        switch (backend) {
            case MLBackend::TORCH:
                resource->tensor = std::make_unique<TorchTensor>(shape);
                break;
            case MLBackend::ONNX:
                resource->tensor = std::make_unique<ONNXTensor>(shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
                break;
        }
    } catch (const std::exception& e) {
        enif_release_resource(resource);
        return make_error(env, e.what());
    }
    
    ERL_NIF_TERM result = enif_make_resource(env, resource);
    enif_release_resource(resource);
    
    return make_ok(env, result);
}

// NIF function table
static ErlNifFunc nif_funcs[] = {
    {"create_model", 1, create_model_nif},
    {"load_model", 2, load_model_nif},
    {"predict", 2, predict_nif},
    {"create_tensor", 2, create_tensor_nif},
    {"torch_create_tensor_from_list", 2, torch_create_tensor_from_list_nif},
    {"torch_tensor_to_list", 1, torch_tensor_to_list_nif},
    {"torch_tensor_shape", 1, torch_tensor_shape_nif},
    {"torch_tensor_dtype", 1, torch_tensor_dtype_nif},
    {"onnx_create_tensor_from_list", 2, onnx_create_tensor_from_list_nif},
    {"onnx_tensor_to_list", 1, onnx_tensor_to_list_nif},
    {"onnx_tensor_shape", 1, onnx_tensor_shape_nif},
    {"onnx_tensor_dtype", 1, onnx_tensor_dtype_nif}
};

static int load(ErlNifEnv* env, void** priv_data, ERL_NIF_TERM load_info) {
    // Initialize atoms
    ATOM_OK = enif_make_atom(env, "ok");
    ATOM_ERROR = enif_make_atom(env, "error");
    ATOM_TORCH = enif_make_atom(env, "torch");
    ATOM_ONNX = enif_make_atom(env, "onnx");
    
    // Create resource types
    MODEL_RESOURCE_TYPE = enif_open_resource_type(
        env, nullptr, "model_resource", model_resource_destructor,
        ERL_NIF_RT_CREATE, nullptr
    );
    
    TENSOR_RESOURCE_TYPE = enif_open_resource_type(
        env, nullptr, "tensor_resource", tensor_resource_destructor,
        ERL_NIF_RT_CREATE, nullptr
    );
    
    if (!MODEL_RESOURCE_TYPE || !TENSOR_RESOURCE_TYPE) {
        return -1;
    }
    
    return 0;
}

ERL_NIF_INIT(synapnif, nif_funcs, load, nullptr, nullptr, nullptr)
