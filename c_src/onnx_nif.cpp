#include "onnx_nif.h"

#ifdef HAVE_ONNX
#include <iostream>

// ONNXModel Implementation
ONNXModel::ONNXModel() : env(ORT_LOGGING_LEVEL_WARNING, "ONNXModel"), loaded(false) {
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
}

bool ONNXModel::load_model(const std::string& path) {
    try {
        session = std::make_unique<Ort::Session>(env, path.c_str(), session_options);
        
        // Get input info
        size_t num_inputs = session->GetInputCount();
        for (size_t i = 0; i < num_inputs; i++) {
            Ort::AllocatorWithDefaultOptions allocator;
            auto input_name = session->GetInputNameAllocated(i, allocator);
            input_names.push_back(std::string(input_name.get()));
            
            auto input_shape_info = session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
            auto input_shape = input_shape_info.GetShape();
            input_shapes.push_back(input_shape);
        }
        
        // Get output info
        size_t num_outputs = session->GetOutputCount();
        for (size_t i = 0; i < num_outputs; i++) {
            Ort::AllocatorWithDefaultOptions allocator;
            auto output_name = session->GetOutputNameAllocated(i, allocator);
            output_names.push_back(std::string(output_name.get()));
            
            auto output_shape_info = session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
            auto output_shape = output_shape_info.GetShape();
            output_shapes.push_back(output_shape);
        }
        
        loaded = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error loading ONNX model: " << e.what() << std::endl;
        loaded = false;
        return false;
    }
}

bool ONNXModel::predict(const std::vector<void*>& inputs, std::vector<void*>& outputs) {
    if (!loaded) {
        return false;
    }
    
    try {
        std::vector<Ort::Value> onnx_inputs;
        for (void* input : inputs) {
            ONNXTensor* tensor = static_cast<ONNXTensor*>(input);
            // Move the tensor value to the input vector
            // Note: This is a simplified approach
            onnx_inputs.emplace_back(std::move(const_cast<Ort::Value&>(tensor->get_ort_value())));
        }
        
        std::vector<Ort::Value> onnx_outputs;
        return run_inference(onnx_inputs, onnx_outputs);
    } catch (const std::exception& e) {
        std::cerr << "Error in ONNX prediction: " << e.what() << std::endl;
        return false;
    }
}

bool ONNXModel::run_inference(const std::vector<Ort::Value>& inputs, std::vector<Ort::Value>& outputs) {
    try {
        std::vector<const char*> input_names_cstr;
        for (const auto& name : input_names) {
            input_names_cstr.push_back(name.c_str());
        }
        
        std::vector<const char*> output_names_cstr;
        for (const auto& name : output_names) {
            output_names_cstr.push_back(name.c_str());
        }
        
        outputs = session->Run(Ort::RunOptions{nullptr}, 
                              input_names_cstr.data(), 
                              inputs.data(), 
                              inputs.size(),
                              output_names_cstr.data(), 
                              output_names.size());
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error in ONNX inference: " << e.what() << std::endl;
        return false;
    }
}

// ONNXTensor Implementation
ONNXTensor::ONNXTensor() : tensor(nullptr) {
    element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    element_size = sizeof(float);
}

ONNXTensor::ONNXTensor(Ort::Value&& t) : tensor(std::move(t)) {
    if (tensor.IsTensor()) {
        auto tensor_info = tensor.GetTensorTypeAndShapeInfo();
        shape = tensor_info.GetShape();
        element_type = tensor_info.GetElementType();
        
        switch (element_type) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                element_size = sizeof(float);
                break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
                element_size = sizeof(double);
                break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
                element_size = sizeof(int32_t);
                break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
                element_size = sizeof(int64_t);
                break;
            default:
                element_size = sizeof(float);
                break;
        }
    }
}

ONNXTensor::ONNXTensor(const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype) 
    : shape(shape), element_type(dtype) {
    
    switch (dtype) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
            element_size = sizeof(float);
            break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
            element_size = sizeof(double);
            break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
            element_size = sizeof(int32_t);
            break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
            element_size = sizeof(int64_t);
            break;
        default:
            element_size = sizeof(float);
            break;
    }
    
    // Calculate total size
    size_t total_size = element_size;
    for (int64_t dim : shape) {
        total_size *= dim;
    }
    
    // Create memory info
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    
    // Allocate memory and create tensor
    void* data = std::aligned_alloc(64, total_size); // 64-byte aligned
    std::memset(data, 0, total_size);
    
    tensor = Ort::Value::CreateTensor(memory_info, data, total_size, shape.data(), shape.size(), dtype);
}

void* ONNXTensor::get_data() {
    if (tensor.IsTensor()) {
        return tensor.GetTensorMutableData<void>();
    }
    return nullptr;
}

const void* ONNXTensor::get_data() const {
    if (tensor.IsTensor()) {
        return tensor.GetTensorData<void>();
    }
    return nullptr;
}

std::vector<int64_t> ONNXTensor::get_shape() const {
    return shape;
}

size_t ONNXTensor::get_size() const {
    size_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

bool ONNXTensor::from_data(const void* data, const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype) {
    try {
        this->shape = shape;
        this->element_type = dtype;
        
        switch (dtype) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                element_size = sizeof(float);
                break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
                element_size = sizeof(double);
                break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
                element_size = sizeof(int32_t);
                break;
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
                element_size = sizeof(int64_t);
                break;
            default:
                element_size = sizeof(float);
                break;
        }
        
        size_t total_size = element_size;
        for (int64_t dim : shape) {
            total_size *= dim;
        }
        
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        // Copy data
        void* tensor_data = std::aligned_alloc(64, total_size);
        std::memcpy(tensor_data, data, total_size);
        
        tensor = Ort::Value::CreateTensor(memory_info, tensor_data, total_size, shape.data(), shape.size(), dtype);
        
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Error creating ONNX tensor from data: " << e.what() << std::endl;
        return false;
    }
}

// ONNX specific NIF functions
ERL_NIF_TERM onnx_create_tensor_from_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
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
    
    new(resource) TensorResource(MLBackend::ONNX);
    
    try {
        auto onnx_tensor = std::make_unique<ONNXTensor>();
        onnx_tensor->from_data(data.data(), shape, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        resource->tensor = std::move(onnx_tensor);
    } catch (const std::exception& e) {
        enif_release_resource(resource);
        return make_error(env, e.what());
    }
    
    ERL_NIF_TERM result = enif_make_resource(env, resource);
    enif_release_resource(resource);
    
    return make_ok(env, result);
}

ERL_NIF_TERM onnx_tensor_to_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    
    TensorResource* resource;
    if (!enif_get_resource(env, argv[0], TENSOR_RESOURCE_TYPE, (void**)&resource)) {
        return enif_make_badarg(env);
    }
    
    if (resource->backend != MLBackend::ONNX) {
        return make_error(env, "Not an ONNX tensor");
    }
    
    ONNXTensor* onnx_tensor = static_cast<ONNXTensor*>(resource->tensor.get());
    
    try {
        const float* data = static_cast<const float*>(onnx_tensor->get_data());
        size_t size = onnx_tensor->get_size();
        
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

ERL_NIF_TERM onnx_tensor_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    
    TensorResource* resource;
    if (!enif_get_resource(env, argv[0], TENSOR_RESOURCE_TYPE, (void**)&resource)) {
        return enif_make_badarg(env);
    }
    
    if (resource->backend != MLBackend::ONNX) {
        return make_error(env, "Not an ONNX tensor");
    }
    
    std::vector<int64_t> shape = resource->tensor->get_shape();
    
    ERL_NIF_TERM list = enif_make_list(env, 0);
    for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
        ERL_NIF_TERM dim = enif_make_long(env, *it);
        list = enif_make_list_cell(env, dim, list);
    }
    
    return make_ok(env, list);
}

ERL_NIF_TERM onnx_tensor_dtype_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    
    TensorResource* resource;
    if (!enif_get_resource(env, argv[0], TENSOR_RESOURCE_TYPE, (void**)&resource)) {
        return enif_make_badarg(env);
    }
    
    if (resource->backend != MLBackend::ONNX) {
        return make_error(env, "Not an ONNX tensor");
    }
    
    ONNXTensor* onnx_tensor = static_cast<ONNXTensor*>(resource->tensor.get());
    ONNXTensorElementDataType dtype = onnx_tensor->get_dtype();
    
    const char* dtype_str;
    switch (dtype) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: dtype_str = "float32"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: dtype_str = "float64"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: dtype_str = "int32"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: dtype_str = "int64"; break;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: dtype_str = "bool"; break;
        default: dtype_str = "unknown"; break;
    }
    
    return make_ok(env, enif_make_atom(env, dtype_str));
}

#else  // !HAVE_ONNX

// Stub implementations when ONNX is not available
ONNXModel::ONNXModel() : loaded(false) {}
bool ONNXModel::load_model(const std::string& path) { return false; }
bool ONNXModel::predict(const std::vector<void*>& inputs, std::vector<void*>& outputs) { return false; }

ONNXTensor::ONNXTensor() : tensor(nullptr), element_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT), element_size(sizeof(float)) {}
ONNXTensor::ONNXTensor(const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype) 
    : tensor(nullptr), shape(shape), element_type(dtype), element_size(sizeof(float)) {}
void* ONNXTensor::get_data() { return nullptr; }
const void* ONNXTensor::get_data() const { return nullptr; }
std::vector<int64_t> ONNXTensor::get_shape() const { return shape; }
size_t ONNXTensor::get_size() const { 
    size_t size = 1;
    for (int64_t dim : shape) size *= dim;
    return size;
}
bool ONNXTensor::from_data(const void* data, const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype) { return false; }

// Stub NIF functions
ERL_NIF_TERM onnx_create_tensor_from_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    return make_error(env, "ONNX support not compiled");
}

ERL_NIF_TERM onnx_tensor_to_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    return make_error(env, "ONNX support not compiled");
}

ERL_NIF_TERM onnx_tensor_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    return make_error(env, "ONNX support not compiled");
}

ERL_NIF_TERM onnx_tensor_dtype_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
    return make_error(env, "ONNX support not compiled");
}

#endif  // HAVE_ONNX
