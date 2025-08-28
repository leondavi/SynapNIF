/*
 * SynapNIF ONNX NIF Implementation
 * 
 * This implements ONNX Runtime bindings following nifinity guide patterns.
 * Key principles:
 * 1. All NIF code in extern "C" block
 * 2. Function table matches Erlang exports exactly
 * 3. Proper argument validation
 * 4. Safe memory handling
 * 5. Resource management for models and sessions
 */

#include "config.h"
#include <erl_nif.h>
#include <cstring>
#include <string>
#include <memory>
#include <vector>
#include <cstdlib>  // for setenv

#ifdef USE_ONNX
#include <onnxruntime/onnxruntime_cxx_api.h>
#endif

// Resource types for ONNX objects
static ErlNifResourceType* ONNX_MODEL_RESOURCE = nullptr;
static ErlNifResourceType* ONNX_SESSION_RESOURCE = nullptr;
static ErlNifResourceType* ONNX_TENSOR_RESOURCE = nullptr;

// Resource structures
struct OnnxModelResource {
#ifdef USE_ONNX
    std::string model_path;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
#else
    void* placeholder;
#endif
    bool is_loaded = false;
};

struct OnnxSessionResource {
#ifdef USE_ONNX
    std::unique_ptr<Ort::Session> session;
    std::unique_ptr<Ort::Env> env;
#else
    void* placeholder;
#endif
    bool is_valid = false;
};

struct OnnxTensorResource {
#ifdef USE_ONNX
    std::unique_ptr<Ort::Value> tensor;
    float* data = nullptr;  // For cleanup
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
    static void onnx_model_destructor(ErlNifEnv* env, void* obj) {
        (void)env;
        OnnxModelResource* model = static_cast<OnnxModelResource*>(obj);
        model->~OnnxModelResource();
    }

    static void onnx_session_destructor(ErlNifEnv* env, void* obj) {
        (void)env;
        OnnxSessionResource* session = static_cast<OnnxSessionResource*>(obj);
        session->~OnnxSessionResource();
    }

    static void onnx_tensor_destructor(ErlNifEnv* env, void* obj) {
        (void)env;
        OnnxTensorResource* tensor = static_cast<OnnxTensorResource*>(obj);
        if (tensor->data) {
            delete[] tensor->data;
            tensor->data = nullptr;
        }
        tensor->~OnnxTensorResource();
    }

    /*
     * load_model/1 - Load an ONNX model from file
     * Args: ModelPath (binary)
     * Returns: {ok, ModelRef} | {error, Reason}
     */
    static ERL_NIF_TERM load_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        // Get model path
        ErlNifBinary path_bin;
        if (!enif_inspect_binary(env, argv[0], &path_bin)) {
            return make_error(env, "Model path must be a binary");
        }

        std::string model_path(reinterpret_cast<const char*>(path_bin.data), path_bin.size);

        try {
            // Create resource
            OnnxModelResource* model_res = static_cast<OnnxModelResource*>(
                enif_alloc_resource(ONNX_MODEL_RESOURCE, sizeof(OnnxModelResource))
            );
            new (model_res) OnnxModelResource();

            // Store model path (actual loading happens in create_session)
            model_res->model_path = model_path;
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
     * unload_model/1 - Unload an ONNX model
     * Args: ModelRef (resource)
     * Returns: ok | {error, Reason}
     */
    static ERL_NIF_TERM unload_model_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        OnnxModelResource* model_res;
        if (!enif_get_resource(env, argv[0], ONNX_MODEL_RESOURCE, reinterpret_cast<void**>(&model_res))) {
            return make_error(env, "Invalid model resource");
        }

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

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        OnnxModelResource* model_res;
        if (!enif_get_resource(env, argv[0], ONNX_MODEL_RESOURCE, reinterpret_cast<void**>(&model_res))) {
            return make_error(env, "Invalid model resource");
        }

        if (!model_res->is_loaded) {
            return make_error(env, "Model not loaded");
        }

        // Create a simple info map
        ERL_NIF_TERM keys[] = {
            enif_make_atom(env, "loaded"),
            enif_make_atom(env, "type"),
            enif_make_atom(env, "path")
        };
        ERL_NIF_TERM values[] = {
            enif_make_atom(env, "true"),
            enif_make_string(env, "onnx", ERL_NIF_LATIN1),
            enif_make_string(env, model_res->model_path.c_str(), ERL_NIF_LATIN1)
        };

        ERL_NIF_TERM map;
        if (!enif_make_map_from_arrays(env, keys, values, 3, &map)) {
            return make_error(env, "Failed to create info map");
        }

        return make_ok(env, map);
#endif
    }

    /*
     * create_session/2 - Create an inference session
     * Args: ModelRef (resource), Options (map)
     * Returns: {ok, SessionRef} | {error, Reason}
     */
    static ERL_NIF_TERM create_session_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        OnnxModelResource* model_res;
        if (!enif_get_resource(env, argv[0], ONNX_MODEL_RESOURCE, reinterpret_cast<void**>(&model_res))) {
            return make_error(env, "Invalid model resource");
        }

        if (!model_res->is_loaded) {
            return make_error(env, "Model not loaded");
        }

        try {
            // Create session resource
            OnnxSessionResource* session_res = static_cast<OnnxSessionResource*>(
                enif_alloc_resource(ONNX_SESSION_RESOURCE, sizeof(OnnxSessionResource))
            );
            new (session_res) OnnxSessionResource();

            // Create ONNX environment and session
            session_res->env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "SynapNIF");
            
            Ort::SessionOptions session_options;
            session_res->session = std::make_unique<Ort::Session>(
                *session_res->env, model_res->model_path.c_str(), session_options
            );
            session_res->is_valid = true;

            // Create Erlang term
            ERL_NIF_TERM session_term = enif_make_resource(env, session_res);
            enif_release_resource(session_res);

            return make_ok(env, session_term);

        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * destroy_session/1 - Destroy an inference session
     * Args: SessionRef (resource)
     * Returns: ok | {error, Reason}
     */
    static ERL_NIF_TERM destroy_session_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        OnnxSessionResource* session_res;
        if (!enif_get_resource(env, argv[0], ONNX_SESSION_RESOURCE, reinterpret_cast<void**>(&session_res))) {
            return make_error(env, "Invalid session resource");
        }

        session_res->session.reset();
        session_res->env.reset();
        session_res->is_valid = false;

        return enif_make_atom(env, "ok");
#endif
    }

    /*
     * run_inference/3 - Run inference with session and input data
     * Args: SessionRef (resource), InputNames (list), InputData (list)
     * Returns: {ok, OutputData} | {error, Reason}
     */
    static ERL_NIF_TERM run_inference_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 3) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        try {
            OnnxSessionResource* session_res;
            if (!enif_get_resource(env, argv[0], ONNX_SESSION_RESOURCE, reinterpret_cast<void**>(&session_res))) {
                return make_error(env, "Invalid session resource");
            }

            if (!session_res->is_valid || !session_res->session) {
                return make_error(env, "Session not valid");
            }

            // Parse input data (expecting list of floats for MNIST example)
            std::vector<float> input_data;
            ERL_NIF_TERM input_list = argv[2];
            ERL_NIF_TERM input_head, input_tail = input_list;
            
            while (enif_get_list_cell(env, input_tail, &input_head, &input_tail)) {
                double value;
                if (!enif_get_double(env, input_head, &value)) {
                    int int_value;
                    if (!enif_get_int(env, input_head, &int_value)) {
                        return make_error(env, "Invalid input value, must be number");
                    }
                    value = static_cast<double>(int_value);
                }
                input_data.push_back(static_cast<float>(value));
            }

            if (input_data.empty()) {
                return make_error(env, "Input data cannot be empty");
            }

            // Get session info
            Ort::AllocatorWithDefaultOptions allocator;
            
            // Get input and output metadata
            size_t num_input_nodes = session_res->session->GetInputCount();
            size_t num_output_nodes = session_res->session->GetOutputCount();
            
            if (num_input_nodes == 0) {
                return make_error(env, "Model has no input nodes");
            }

            // Get input node info
            Ort::TypeInfo input_type_info = session_res->session->GetInputTypeInfo(0);
            auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
            auto input_dims = input_tensor_info.GetShape();
            
            // Calculate expected input size (for MNIST: 1x1x28x28 = 784)
            int64_t input_size = 1;
            for (auto dim : input_dims) {
                if (dim > 0) input_size *= dim;
            }
            
            // For MNIST, we expect 784 values (28x28)
            if (input_data.size() != static_cast<size_t>(input_size)) {
                // Auto-pad or truncate for MNIST compatibility
                input_data.resize(input_size, 0.0f);
            }

            // Get input and output names
            auto input_name = session_res->session->GetInputNameAllocated(0, allocator);
            std::vector<const char*> input_node_names = {input_name.get()};
            
            auto output_name = session_res->session->GetOutputNameAllocated(0, allocator);
            std::vector<const char*> output_node_names = {output_name.get()};

            // Create input tensor
            Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info, 
                input_data.data(), 
                input_data.size(), 
                input_dims.data(), 
                input_dims.size()
            );

            // Run inference
            std::vector<Ort::Value> input_tensors;
            input_tensors.push_back(std::move(input_tensor));
            
            auto output_tensors = session_res->session->Run(
                Ort::RunOptions{nullptr}, 
                input_node_names.data(), 
                input_tensors.data(), 
                1, 
                output_node_names.data(), 
                1
            );

            if (output_tensors.empty()) {
                return make_error(env, "No output from inference");
            }

            // Extract output data
            float* output_data = output_tensors[0].GetTensorMutableData<float>();
            auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
            
            int64_t output_size = 1;
            for (auto dim : output_shape) {
                output_size *= dim;
            }

            // Convert output to Erlang list
            std::vector<ERL_NIF_TERM> output_elements;
            output_elements.reserve(output_size);
            
            for (int64_t i = 0; i < output_size; i++) {
                output_elements.push_back(enif_make_double(env, static_cast<double>(output_data[i])));
            }
            
            ERL_NIF_TERM output_list = enif_make_list_from_array(env, output_elements.data(), output_elements.size());
            return make_ok(env, output_list);

        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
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

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        try {
            OnnxModelResource* model_res;
            if (!enif_get_resource(env, argv[0], ONNX_MODEL_RESOURCE, reinterpret_cast<void**>(&model_res))) {
                return make_error(env, "Invalid model resource");
            }

            if (!model_res->is_loaded) {
                return make_error(env, "Model not loaded");
            }

            // Parse input data
            std::vector<float> input_data;
            ERL_NIF_TERM input_list = argv[1];
            ERL_NIF_TERM input_head, input_tail = input_list;
            
            while (enif_get_list_cell(env, input_tail, &input_head, &input_tail)) {
                double value;
                if (!enif_get_double(env, input_head, &value)) {
                    int int_value;
                    if (!enif_get_int(env, input_head, &int_value)) {
                        return make_error(env, "Invalid input value, must be number");
                    }
                    value = static_cast<double>(int_value);
                }
                input_data.push_back(static_cast<float>(value));
            }

            if (input_data.empty()) {
                return make_error(env, "Input data cannot be empty");
            }

            // Create temporary session for prediction
            Ort::Env env_local(ORT_LOGGING_LEVEL_WARNING, "SynapNIF_Predict");
            Ort::SessionOptions session_options;
            Ort::Session session(env_local, model_res->model_path.c_str(), session_options);

            // Get session info
            Ort::AllocatorWithDefaultOptions allocator;
            
            size_t num_input_nodes = session.GetInputCount();
            if (num_input_nodes == 0) {
                return make_error(env, "Model has no input nodes");
            }

            // Get input node info
            Ort::TypeInfo input_type_info = session.GetInputTypeInfo(0);
            auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
            auto input_dims = input_tensor_info.GetShape();
            
            // Calculate expected input size
            int64_t input_size = 1;
            for (auto dim : input_dims) {
                if (dim > 0) input_size *= dim;
            }
            
            // Resize input data to match expected size
            if (input_data.size() != static_cast<size_t>(input_size)) {
                input_data.resize(input_size, 0.0f);
            }

            // Get input and output names
            auto input_name = session.GetInputNameAllocated(0, allocator);
            std::vector<const char*> input_node_names = {input_name.get()};
            
            auto output_name = session.GetOutputNameAllocated(0, allocator);
            std::vector<const char*> output_node_names = {output_name.get()};

            // Create input tensor
            Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info, 
                input_data.data(), 
                input_data.size(), 
                input_dims.data(), 
                input_dims.size()
            );

            // Run inference
            std::vector<Ort::Value> input_tensors;
            input_tensors.push_back(std::move(input_tensor));
            
            auto output_tensors = session.Run(
                Ort::RunOptions{nullptr}, 
                input_node_names.data(), 
                input_tensors.data(), 
                1, 
                output_node_names.data(), 
                1
            );

            if (output_tensors.empty()) {
                return make_error(env, "No output from inference");
            }

            // Extract output data
            float* output_data = output_tensors[0].GetTensorMutableData<float>();
            auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
            
            int64_t output_size = 1;
            for (auto dim : output_shape) {
                output_size *= dim;
            }

            // Convert output to Erlang list
            std::vector<ERL_NIF_TERM> output_elements;
            output_elements.reserve(output_size);
            
            for (int64_t i = 0; i < output_size; i++) {
                output_elements.push_back(enif_make_double(env, static_cast<double>(output_data[i])));
            }
            
            ERL_NIF_TERM output_list = enif_make_list_from_array(env, output_elements.data(), output_elements.size());
            return make_ok(env, output_list);

        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * get_input_names/1 - Get input names for a model
     * Args: ModelRef (resource)
     * Returns: {ok, Names} | {error, Reason}
     */
    static ERL_NIF_TERM get_input_names_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        // Placeholder implementation
        ERL_NIF_TERM names_list = enif_make_list(env, 0);
        return make_ok(env, names_list);
#endif
    }

    /*
     * get_output_names/1 - Get output names for a model
     * Args: ModelRef (resource)
     * Returns: {ok, Names} | {error, Reason}
     */
    static ERL_NIF_TERM get_output_names_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        // Placeholder implementation
        ERL_NIF_TERM names_list = enif_make_list(env, 0);
        return make_ok(env, names_list);
#endif
    }

    /*
     * get_input_shape/2 - Get input shape for a specific input
     * Args: ModelRef (resource), InputName (binary)
     * Returns: {ok, Shape} | {error, Reason}
     */
    static ERL_NIF_TERM get_input_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        // Placeholder implementation
        ERL_NIF_TERM shape_list = enif_make_list(env, 0);
        return make_ok(env, shape_list);
#endif
    }

    /*
     * get_output_shape/2 - Get output shape for a specific output
     * Args: ModelRef (resource), OutputName (binary)
     * Returns: {ok, Shape} | {error, Reason}
     */
    static ERL_NIF_TERM get_output_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 2) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        // Placeholder implementation
        ERL_NIF_TERM shape_list = enif_make_list(env, 0);
        return make_ok(env, shape_list);
#endif
    }

    /*
     * test_onnx/0 - Test ONNX functionality
     * Returns: {ok, Message} | {error, Reason}
     */
    static ERL_NIF_TERM test_onnx_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 0) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        const char* message = "ONNX NIF is working!";
        return make_ok(env, enif_make_string(env, message, ERL_NIF_LATIN1));
#endif
    }

    /*
     * get_onnx_version/0 - Get ONNX Runtime version
     * Returns: {ok, Version} | {error, Reason}
     */
    static ERL_NIF_TERM get_onnx_version_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 0) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        const char* version = OrtGetApiBase()->GetVersionString();
        return make_ok(env, enif_make_string(env, version, ERL_NIF_LATIN1));
#endif
    }

    /*
     * create_tensor/3 - Create ONNX tensor from data and shape
     * Args: Data (list), Shape (list), DataType (atom)
     * Returns: {ok, TensorRef} | {error, Reason}
     */
    static ERL_NIF_TERM create_tensor_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 3) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        try {
            // Parse data list
            ERL_NIF_TERM data_list = argv[0];
            ERL_NIF_TERM shape_list = argv[1];
            
            unsigned int data_length;
            if (!enif_get_list_length(env, data_list, &data_length)) {
                return make_error(env, "Invalid data list");
            }

            unsigned int shape_length;
            if (!enif_get_list_length(env, shape_list, &shape_length)) {
                return make_error(env, "Invalid shape list");
            }

            // Extract data
            std::vector<float> data_vec;
            data_vec.reserve(data_length);
            
            ERL_NIF_TERM head, tail = data_list;
            while (enif_get_list_cell(env, tail, &head, &tail)) {
                double value;
                if (!enif_get_double(env, head, &value)) {
                    return make_error(env, "Invalid data element");
                }
                data_vec.push_back(static_cast<float>(value));
            }

            // Extract shape
            std::vector<int64_t> shape_vec;
            shape_vec.reserve(shape_length);
            
            tail = shape_list;
            while (enif_get_list_cell(env, tail, &head, &tail)) {
                long value;
                if (!enif_get_long(env, head, &value)) {
                    return make_error(env, "Invalid shape element");
                }
                shape_vec.push_back(static_cast<int64_t>(value));
            }

            // Calculate total size
            size_t total_size = 1;
            for (auto dim : shape_vec) {
                total_size *= dim;
            }

            if (total_size != data_vec.size()) {
                return make_error(env, "Data size doesn't match shape");
            }

            // Create ONNX tensor
            Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            
            // Allocate memory for tensor data
            float* tensor_data = new float[data_vec.size()];
            std::copy(data_vec.begin(), data_vec.end(), tensor_data);

            auto tensor_value = Ort::Value::CreateTensor<float>(
                memory_info, tensor_data, data_vec.size(), shape_vec.data(), shape_vec.size()
            );

            // Create resource to hold the tensor
            OnnxTensorResource* tensor_res = (OnnxTensorResource*)enif_alloc_resource(ONNX_TENSOR_RESOURCE, sizeof(OnnxTensorResource));
            if (!tensor_res) {
                delete[] tensor_data;
                return make_error(env, "Failed to allocate tensor resource");
            }

            new (tensor_res) OnnxTensorResource();
            tensor_res->tensor = std::make_unique<Ort::Value>(std::move(tensor_value));
            tensor_res->data = tensor_data;  // Store pointer for cleanup

            ERL_NIF_TERM tensor_term = enif_make_resource(env, tensor_res);
            enif_release_resource(tensor_res);

            return make_ok(env, tensor_term);

        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * tensor_to_list/1 - Convert ONNX tensor to list
     * Args: TensorRef (resource)
     * Returns: {ok, DataList} | {error, Reason}
     */
    static ERL_NIF_TERM tensor_to_list_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        try {
            OnnxTensorResource* tensor_res;
            if (!enif_get_resource(env, argv[0], ONNX_TENSOR_RESOURCE, (void**)&tensor_res)) {
                return make_error(env, "Invalid tensor reference");
            }

            if (!tensor_res->tensor) {
                return make_error(env, "Tensor is null");
            }

            // Get tensor info
            auto type_info = tensor_res->tensor->GetTensorTypeAndShapeInfo();
            auto shape = type_info.GetShape();
            size_t element_count = type_info.GetElementCount();

            // Get data pointer
            float* data = tensor_res->tensor->GetTensorMutableData<float>();

            // Convert to Erlang list
            std::vector<ERL_NIF_TERM> data_terms;
            data_terms.reserve(element_count);

            for (size_t i = 0; i < element_count; ++i) {
                data_terms.push_back(enif_make_double(env, static_cast<double>(data[i])));
            }

            ERL_NIF_TERM data_list = enif_make_list_from_array(env, data_terms.data(), data_terms.size());
            return make_ok(env, data_list);

        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * tensor_shape/1 - Get ONNX tensor shape
     * Args: TensorRef (resource)
     * Returns: {ok, ShapeList} | {error, Reason}
     */
    static ERL_NIF_TERM tensor_shape_nif(ErlNifEnv* env, int argc, const ERL_NIF_TERM argv[]) {
        if (argc != 1) {
            return enif_make_badarg(env);
        }

#ifndef USE_ONNX
        return make_error(env, "ONNX support not compiled");
#else
        try {
            OnnxTensorResource* tensor_res;
            if (!enif_get_resource(env, argv[0], ONNX_TENSOR_RESOURCE, (void**)&tensor_res)) {
                return make_error(env, "Invalid tensor reference");
            }

            if (!tensor_res->tensor) {
                return make_error(env, "Tensor is null");
            }

            // Get tensor shape
            auto type_info = tensor_res->tensor->GetTensorTypeAndShapeInfo();
            auto shape = type_info.GetShape();

            // Convert to Erlang list
            std::vector<ERL_NIF_TERM> shape_terms;
            shape_terms.reserve(shape.size());

            for (auto dim : shape) {
                shape_terms.push_back(enif_make_long(env, static_cast<long>(dim)));
            }

            ERL_NIF_TERM shape_list = enif_make_list_from_array(env, shape_terms.data(), shape_terms.size());
            return make_ok(env, shape_list);

        } catch (const std::exception& e) {
            return make_error(env, e.what());
        }
#endif
    }

    /*
     * Function table - CRITICAL: Must match Erlang exports exactly!
     * This table MUST match the -export declarations in synap_onnx_nif.erl
     */
    static ErlNifFunc nif_funcs[] = {
        {"load_model_nif", 1, load_model_nif, 0},
        {"unload_model", 1, unload_model_nif, 0},
        {"get_model_info", 1, get_model_info_nif, 0},
        {"create_session", 2, create_session_nif, 0},
        {"destroy_session", 1, destroy_session_nif, 0},
        {"run_inference", 3, run_inference_nif, 0},
        {"predict", 2, predict_nif, 0},
        {"get_input_names", 1, get_input_names_nif, 0},
        {"get_output_names", 1, get_output_names_nif, 0},
        {"get_input_shape", 2, get_input_shape_nif, 0},
        {"get_output_shape", 2, get_output_shape_nif, 0},
        {"test_onnx", 0, test_onnx_nif, 0},
        {"get_onnx_version", 0, get_onnx_version_nif, 0},
        {"create_tensor", 3, create_tensor_nif, 0},
        {"tensor_to_list", 1, tensor_to_list_nif, 0},
        {"tensor_shape", 1, tensor_shape_nif, 0}
    };

    /*
     * NIF loading/unloading callbacks
     */
    static int load_nif(ErlNifEnv* env, void** priv_data, ERL_NIF_TERM load_info) {
        (void)priv_data;
        (void)load_info;
        
        // Suppress ONNX schema registration warnings
        #ifdef USE_ONNX
        setenv("ORT_LOGGING_LEVEL", "3", 0);  // ERROR level only
        setenv("GLOG_minloglevel", "3", 0);   // Suppress Google logging
        #endif
        
        // Create resource types
        ONNX_MODEL_RESOURCE = enif_open_resource_type(
            env, NULL, "onnx_model", onnx_model_destructor,
            (ErlNifResourceFlags)(ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER), NULL
        );

        ONNX_SESSION_RESOURCE = enif_open_resource_type(
            env, NULL, "onnx_session", onnx_session_destructor,
            (ErlNifResourceFlags)(ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER), NULL
        );

        ONNX_TENSOR_RESOURCE = enif_open_resource_type(
            env, NULL, "onnx_tensor", onnx_tensor_destructor,
            (ErlNifResourceFlags)(ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER), NULL
        );

        return (ONNX_MODEL_RESOURCE && ONNX_SESSION_RESOURCE && ONNX_TENSOR_RESOURCE) ? 0 : 1;
    }

    /*
     * NIF module initialization
     * The module_name MUST match the Erlang module name exactly.
     */
    ERL_NIF_INIT(synap_onnx_nif, nif_funcs, load_nif, NULL, NULL, NULL)

} // End extern "C"
