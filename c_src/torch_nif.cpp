#include "torch_nif.h"
#include <iostream>

// TorchModel Implementation
TorchModel::TorchModel() : loaded(false) {}

bool TorchModel::load_model(const std::string& path) {
    try {
        module = torch::jit::load(path);
        module.eval();
        loaded = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading PyTorch model: " << e.what() << std::endl;
        loaded = false;
        return false;
    }
}

bool TorchModel::predict(const std::vector<void*>& inputs, std::vector<void*>& outputs) {
    if (!loaded) {
        return false;
    }
    
    try {
        std::vector<torch::Tensor> torch_inputs;
        for (void* input : inputs) {
            TorchTensor* tensor = static_cast<TorchTensor*>(input);
            torch_inputs.push_back(tensor->get_tensor());
        }
        
        std::vector<torch::Tensor> torch_outputs;
        return forward(torch_inputs, torch_outputs);
    } catch (const std::exception& e) {
        std::cerr << "Error in PyTorch prediction: " << e.what() << std::endl;
        return false;
    }
}

bool TorchModel::forward(const std::vector<torch::Tensor>& inputs, std::vector<torch::Tensor>& outputs) {
    try {
        std::vector<torch::jit::IValue> torch_inputs;
        for (const auto& tensor : inputs) {
            torch_inputs.push_back(tensor);
        }
        
        torch::jit::IValue result = module.forward(torch_inputs);
        
        if (result.isTuple()) {
            auto tuple = result.toTuple();
            for (const auto& element : tuple->elements()) {
                if (element.isTensor()) {
                    outputs.push_back(element.toTensor());
                }
            }
        } else if (result.isTensor()) {
            outputs.push_back(result.toTensor());
        } else {
            return false;
        }
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error in forward pass: " << e.what() << std::endl;
        return false;
    }
}

// TorchTensor Implementation
TorchTensor::TorchTensor() {
    tensor = torch::empty({0});
}

TorchTensor::TorchTensor(const torch::Tensor& t) : tensor(t) {}

TorchTensor::TorchTensor(const std::vector<int64_t>& shape, torch::ScalarType dtype) {
    tensor = torch::zeros(shape, torch::TensorOptions().dtype(dtype));
}

void* TorchTensor::get_data() {
    return tensor.data_ptr();
}

const void* TorchTensor::get_data() const {
    return tensor.data_ptr();
}

std::vector<int64_t> TorchTensor::get_shape() const {
    std::vector<int64_t> shape;
    for (int64_t size : tensor.sizes()) {
        shape.push_back(size);
    }
    return shape;
}

size_t TorchTensor::get_size() const {
    return tensor.numel();
}

bool TorchTensor::from_data(const void* data, const std::vector<int64_t>& shape, torch::ScalarType dtype) {
    try {
        tensor = torch::from_blob(
            const_cast<void*>(data), 
            shape, 
            torch::TensorOptions().dtype(dtype)
        ).clone();
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error creating tensor from data: " << e.what() << std::endl;
        return false;
    }
}

// PyTorch specific NIF functions
ERL_NIF_TERM torch_create_tensor_from_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    
    // Parse shape
    unsigned int shape_length;
    if (!enif_get_list_length(env, argv[1], &shape_length)) {
        return enif_make_badarg(env);
    }
    
    std::vector<int64_t> shape;
    ERL_NIF_TERM head, tail = argv[1];
    
    for (unsigned int i = 0; i < shape_length; i++) {
        if (!enif_get_list_cell(env, tail, &head, &tail)) {
            return enif_make_badarg(env);
        }
        
        long dim;
        if (!enif_get_long(env, head, &dim)) {
            return enif_make_badarg(env);
        }
        shape.push_back(static_cast<int64_t>(dim));
    }
    
    // Parse data list
    unsigned int data_length;
    if (!enif_get_list_length(env, argv[0], &data_length)) {
        return enif_make_badarg(env);
    }
    
    // Calculate expected size
    int64_t expected_size = 1;
    for (int64_t dim : shape) {
        expected_size *= dim;
    }
    
    if (data_length != expected_size) {
        return make_error(env, "Data length doesn't match shape");
    }
    
    std::vector<float> data(data_length);
    tail = argv[0];
    
    for (unsigned int i = 0; i < data_length; i++) {
        if (!enif_get_list_cell(env, tail, &head, &tail)) {
            return enif_make_badarg(env);
        }
        
        double value;
        if (!enif_get_double(env, head, &value)) {
            return enif_make_badarg(env);
        }
        data[i] = static_cast<float>(value);
    }
    
    TensorResource* resource = static_cast<TensorResource*>(
        enif_alloc_resource(TENSOR_RESOURCE_TYPE, sizeof(TensorResource))
    );
    
    new(resource) TensorResource(MLBackend::TORCH);
    
    try {
        auto torch_tensor = std::make_unique<TorchTensor>();
        torch_tensor->from_data(data.data(), shape, torch::kFloat32);
        resource->tensor = std::move(torch_tensor);
    } catch (const std::exception& e) {
        enif_release_resource(resource);
        return make_error(env, e.what());
    }
    
    ERL_NIF_TERM result = enif_make_resource(env, resource);
    enif_release_resource(resource);
    
    return make_ok(env, result);
}

ERL_NIF_TERM torch_tensor_to_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    
    TensorResource* resource;
    if (!enif_get_resource(env, argv[0], TENSOR_RESOURCE_TYPE, (void**)&resource)) {
        return enif_make_badarg(env);
    }
    
    if (resource->backend != MLBackend::TORCH) {
        return make_error(env, "Not a PyTorch tensor");
    }
    
    TorchTensor* torch_tensor = static_cast<TorchTensor*>(resource->tensor.get());
    const torch::Tensor& tensor = torch_tensor->get_tensor();
    
    try {
        // Convert to contiguous float tensor
        torch::Tensor flat_tensor = tensor.contiguous().to(torch::kFloat32).flatten();
        float* data = flat_tensor.data_ptr<float>();
        size_t size = flat_tensor.numel();
        
        ERL_NIF_TERM list = enif_make_list(env, 0);
        for (int64_t i = size - 1; i >= 0; i--) {
            ERL_NIF_TERM value = enif_make_double(env, static_cast<double>(data[i]));
            list = enif_make_list_cell(env, value, list);
        }
        
        return make_ok(env, list);
    } catch (const std::exception& e) {
        return make_error(env, e.what());
    }
}

ERL_NIF_TERM torch_tensor_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    
    TensorResource* resource;
    if (!enif_get_resource(env, argv[0], TENSOR_RESOURCE_TYPE, (void**)&resource)) {
        return enif_make_badarg(env);
    }
    
    if (resource->backend != MLBackend::TORCH) {
        return make_error(env, "Not a PyTorch tensor");
    }
    
    std::vector<int64_t> shape = resource->tensor->get_shape();
    
    ERL_NIF_TERM list = enif_make_list(env, 0);
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
        ERL_NIF_TERM dim = enif_make_long(env, *it);
        list = enif_make_list_cell(env, dim, list);
    }
    
    return make_ok(env, list);
}

ERL_NIF_TERM torch_tensor_dtype_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    
    TensorResource* resource;
    if (!enif_get_resource(env, argv[0], TENSOR_RESOURCE_TYPE, (void**)&resource)) {
        return enif_make_badarg(env);
    }
    
    if (resource->backend != MLBackend::TORCH) {
        return make_error(env, "Not a PyTorch tensor");
    }
    
    TorchTensor* torch_tensor = static_cast<TorchTensor*>(resource->tensor.get());
    torch::ScalarType dtype = torch_tensor->get_dtype();
    
    const char* dtype_str;
    switch (dtype) {
        case torch::kFloat32: dtype_str = "float32"; break;
        case torch::kFloat64: dtype_str = "float64"; break;
        case torch::kInt32: dtype_str = "int32"; break;
        case torch::kInt64: dtype_str = "int64"; break;
        case torch::kBool: dtype_str = "bool"; break;
        default: dtype_str = "unknown"; break;
    }
    
    return make_ok(env, enif_make_atom(env, dtype_str));
}
