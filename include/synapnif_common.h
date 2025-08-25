#ifndef SYNAPNIF_COMMON_H
#define SYNAPNIF_COMMON_H

#include <erl_nif.h>
#include <string>
#include <memory>
#include <map>
#include <vector>

// ML Backend Types
enum class MLBackend {
    TORCH,
    ONNX
};

// Forward declarations
class TorchModel;
class ONNXModel;
class TorchTensor;
class ONNXTensor;

// Common Model Interface
class IMLModel {
public:
    virtual ~IMLModel() = default;
    virtual bool load_model(const std::string& path) = 0;
    virtual bool predict(const std::vector<void*>& inputs, std::vector<void*>& outputs) = 0;
    virtual MLBackend get_backend() const = 0;
};

// Common Tensor Interface
class IMLTensor {
public:
    virtual ~IMLTensor() = default;
    virtual void* get_data() = 0;
    virtual const void* get_data() const = 0;
    virtual std::vector<int64_t> get_shape() const = 0;
    virtual size_t get_size() const = 0;
    virtual MLBackend get_backend() const = 0;
};

// Resource management
struct ModelResource {
    std::unique_ptr<IMLModel> model;
    MLBackend backend;
    std::string model_path;
    bool is_loaded;
    
    ModelResource(MLBackend b) : backend(b), is_loaded(false) {}
};

struct TensorResource {
    std::unique_ptr<IMLTensor> tensor;
    MLBackend backend;
    
    TensorResource(MLBackend b) : backend(b) {}
};

// Global resource types
extern ErlNifResourceType* MODEL_RESOURCE_TYPE;
extern ErlNifResourceType* TENSOR_RESOURCE_TYPE;

// Utility functions
MLBackend atom_to_backend(ERL_NIF_TERM atom);
ERL_NIF_TERM backend_to_atom(ErlNifEnv* env, MLBackend backend);
ERL_NIF_TERM make_error(ErlNifEnv* env, const char* reason);
ERL_NIF_TERM make_ok(ErlNifEnv* env, ERL_NIF_TERM value);
ERL_NIF_TERM make_ok(ErlNifEnv* env);

// Common NIF functions
ERL_NIF_TERM create_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM load_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM predict_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM create_tensor_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);

#endif // SYNAPNIF_COMMON_H
