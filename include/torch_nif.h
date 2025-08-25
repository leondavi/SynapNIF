#ifndef TORCH_NIF_H
#define TORCH_NIF_H

#include "synapnif_common.h"
#include <torch/torch.h>
#include <torch/script.h>

class TorchModel : public IMLModel {
private:
    torch::jit::script::Module module;
    bool loaded;

public:
    TorchModel();
    ~TorchModel() override = default;
    
    bool load_model(const std::string& path) override;
    bool predict(const std::vector<void*>& inputs, std::vector<void*>& outputs) override;
    MLBackend get_backend() const override { return MLBackend::TORCH; }
    
    // PyTorch specific methods
    torch::jit::script::Module& get_module() { return module; }
    bool forward(const std::vector<torch::Tensor>& inputs, std::vector<torch::Tensor>& outputs);
};

class TorchTensor : public IMLTensor {
private:
    torch::Tensor tensor;

public:
    TorchTensor();
    TorchTensor(const torch::Tensor& t);
    TorchTensor(const std::vector<int64_t>& shape, torch::ScalarType dtype = torch::kFloat32);
    ~TorchTensor() override = default;
    
    void* get_data() override;
    const void* get_data() const override;
    std::vector<int64_t> get_shape() const override;
    size_t get_size() const override;
    MLBackend get_backend() const override { return MLBackend::TORCH; }
    
    // PyTorch specific methods
    torch::Tensor& get_tensor() { return tensor; }
    const torch::Tensor& get_tensor() const { return tensor; }
    bool from_data(const void* data, const std::vector<int64_t>& shape, torch::ScalarType dtype);
    torch::ScalarType get_dtype() const { return tensor.scalar_type(); }
};

// PyTorch specific NIF functions
ERL_NIF_TERM torch_create_tensor_from_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM torch_tensor_to_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM torch_tensor_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);
ERL_NIF_TERM torch_tensor_dtype_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]);

#endif // TORCH_NIF_H
