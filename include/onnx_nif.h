#ifndef ONNX_NIF_H
#define ONNX_NIF_H

#include "synapnif_common.h"

#ifdef HAVE_ONNX
#include <onnxruntime_cxx_api.h>
#include <memory>
#else
// Forward declarations for when ONNX is not available
namespace Ort {
    class Value;
    class Session;
    class Env;
    class SessionOptions;
}
typedef int ONNXTensorElementDataType;
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT 1
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE 11
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 6
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 7
#define ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL 9
#endif

class ONNXModel : public IMLModel {
private:
#ifdef HAVE_ONNX
    std::unique_ptr<Ort::Session> session;
    Ort::Env env;
    Ort::SessionOptions session_options;
#endif
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<std::vector<int64_t>> output_shapes;
    bool loaded;

public:
    ONNXModel();
    ~ONNXModel() override = default;
    
    bool load_model(const std::string& path) override;
    bool predict(const std::vector<void*>& inputs, std::vector<void*>& outputs) override;
    MLBackend get_backend() const override { return MLBackend::ONNX; }
    
    // ONNX specific methods
    const std::vector<std::string>& get_input_names() const { return input_names; }
    const std::vector<std::string>& get_output_names() const { return output_names; }
    const std::vector<std::vector<int64_t>>& get_input_shapes() const { return input_shapes; }
    const std::vector<std::vector<int64_t>>& get_output_shapes() const { return output_shapes; }
#ifdef HAVE_ONNX
    bool run_inference(const std::vector<Ort::Value>& inputs, std::vector<Ort::Value>& outputs);
#else
    bool run_inference(const std::vector<void*>& inputs, std::vector<void*>& outputs) { return false; }
#endif
};

class ONNXTensor : public IMLTensor {
private:
#ifdef HAVE_ONNX
    Ort::Value tensor;
#else
    void* tensor;
#endif
    std::vector<int64_t> shape;
    ONNXTensorElementDataType element_type;
    size_t element_size;

public:
    ONNXTensor();
#ifdef HAVE_ONNX
    ONNXTensor(Ort::Value&& t);
#endif
    ONNXTensor(const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype);
    ~ONNXTensor() override = default;
    
    void* get_data() override;
    const void* get_data() const override;
    std::vector<int64_t> get_shape() const override;
    size_t get_size() const override;
    MLBackend get_backend() const override { return MLBackend::ONNX; }
    
    // ONNX specific methods
#ifdef HAVE_ONNX
    Ort::Value& get_ort_value() { return tensor; }
    const Ort::Value& get_ort_value() const { return tensor; }
#endif
    bool from_data(const void* data, const std::vector<int64_t>& shape, ONNXTensorElementDataType dtype);
    ONNXTensorElementDataType get_dtype() const { return element_type; }
    size_t get_element_size() const { return element_size; }
};

// ONNX specific NIF functions
ERL_NIF_TERM onnx_create_tensor_from_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM onnx_tensor_to_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM onnx_tensor_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM onnx_tensor_dtype_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);

#endif // ONNX_NIF_H
