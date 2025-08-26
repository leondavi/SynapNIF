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

#ifdef USE_ONNX
#include <onnxruntime/onnxruntime_cxx_api.h>
#endif

// Resource types for ONNX objects
static ErlNifResourceType* ONNX_MODEL_RESOURCE = nullptr;
static ErlNifResourceType* ONNX_SESSION_RESOURCE = nullptr;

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
        // Placeholder implementation
        return make_error(env, "Inference not implemented yet");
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
        // Placeholder implementation
        return make_error(env, "Predict not implemented yet");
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
        {"get_onnx_version", 0, get_onnx_version_nif, 0}
    };

    /*
     * NIF loading/unloading callbacks
     */
    static int load_nif(ErlNifEnv* env, void** priv_data, ERL_NIF_TERM load_info) {
        (void)priv_data;
        (void)load_info;
        
        // Create resource types
        ONNX_MODEL_RESOURCE = enif_open_resource_type(
            env, NULL, "onnx_model", onnx_model_destructor,
            (ErlNifResourceFlags)(ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER), NULL
        );

        ONNX_SESSION_RESOURCE = enif_open_resource_type(
            env, NULL, "onnx_session", onnx_session_destructor,
            (ErlNifResourceFlags)(ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER), NULL
        );

        return (ONNX_MODEL_RESOURCE && ONNX_SESSION_RESOURCE) ? 0 : 1;
    }

    /*
     * NIF module initialization
     * The module_name MUST match the Erlang module name exactly.
     */
    ERL_NIF_INIT(synap_onnx_nif, nif_funcs, load_nif, NULL, NULL, NULL)

} // End extern "C"
