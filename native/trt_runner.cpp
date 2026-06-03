// trt_runner.cpp — Native TensorRT 11 inference + engine compilation.
//
// Provides a C API for Rust FFI:
//   trt_compile() — compile ONNX model to serialized TRT engine
//   trt_create()  — load engine, create context, pre-allocate GPU buffers
//   trt_infer()   — copy inputs to GPU, run inference, synchronize
//   trt_destroy() — cleanup
//
// Expects AutoCast mixed-precision ONNX (Cast nodes around MatMul/Gemm).
// TRT 11 strongly-typed mode — precision from ONNX graph types.
//
// Built automatically by ignite-ms's build.rs via the `cc` crate.
// Requires: TensorRT 11 headers (NvInfer.h), CUDA toolkit, nvonnxparser.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

// TRT logger (required by the runtime)
class SimpleLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            fprintf(stderr, "[TRT] %s\n", msg);
        }
    }
};

static SimpleLogger gLogger;

struct TrtRunner {
    nvinfer1::IRuntime* runtime;
    nvinfer1::ICudaEngine* engine;
    nvinfer1::IExecutionContext* context;
    cudaStream_t compute_stream;
    cudaStream_t copy_stream;
    cudaEvent_t compute_done;

    // Pre-allocated buffers
    void* d_input_ids;
    void* d_attention_mask;
    void* d_token_type_ids;
    void* d_output;
    float* h_output;

    int batch_size;
    int seq_len;
    int hidden_dim;
    int gpu_id;
    int has_token_type_ids;
};

extern "C" {

// Compile an ONNX model to a serialized TRT engine file.
// TRT 11 strongly-typed — precision from ONNX graph (AutoCast mixed-precision).
// Returns 0 on success, -1 on failure.
int trt_compile(
    const char* onnx_path,
    const char* engine_path,
    int min_batch, int opt_batch, int max_batch,
    int min_seq, int opt_seq, int max_seq,
    int fp16
) {
    fprintf(stderr, "[trt_compile] ONNX: %s\n", onnx_path);
    fprintf(stderr, "[trt_compile] Output: %s\n", engine_path);
    fprintf(stderr, "[trt_compile] Shapes: batch=[%d,%d,%d] seq=[%d,%d,%d] fp16=%d\n",
            min_batch, opt_batch, max_batch, min_seq, opt_seq, max_seq, fp16);

    nvinfer1::IBuilder* builder = nvinfer1::createInferBuilder(gLogger);
    if (!builder) {
        fprintf(stderr, "[trt_compile] failed to create builder\n");
        return -1;
    }

    const uint32_t flags = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
    nvinfer1::INetworkDefinition* network = builder->createNetworkV2(flags);
    if (!network) {
        fprintf(stderr, "[trt_compile] failed to create network\n");
        delete builder;
        return -1;
    }

    nvonnxparser::IParser* parser = nvonnxparser::createParser(*network, gLogger);
    if (!parser) {
        fprintf(stderr, "[trt_compile] failed to create ONNX parser\n");
        delete network;
        delete builder;
        return -1;
    }

    fprintf(stderr, "[trt_compile] parsing ONNX model...\n");
    if (!parser->parseFromFile(onnx_path,
            static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        fprintf(stderr, "[trt_compile] ONNX parse failed:\n");
        for (int i = 0; i < parser->getNbErrors(); i++) {
            fprintf(stderr, "  %s\n", parser->getError(i)->desc());
        }
        delete parser;
        delete network;
        delete builder;
        return -1;
    }
    fprintf(stderr, "[trt_compile] ONNX parsed: %d inputs, %d outputs\n",
            network->getNbInputs(), network->getNbOutputs());

    for (int i = 0; i < network->getNbInputs(); i++) {
        auto* inp = network->getInput(i);
        fprintf(stderr, "[trt_compile]   input[%d]: %s\n", i, inp->getName());
    }
    for (int i = 0; i < network->getNbOutputs(); i++) {
        auto* out = network->getOutput(i);
        fprintf(stderr, "[trt_compile]   output[%d]: %s\n", i, out->getName());
    }

    nvinfer1::IBuilderConfig* config = builder->createBuilderConfig();
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, (size_t)32 << 30);

    (void)fp16; // TRT 11: precision is controlled by the ONNX graph types (strongly-typed always on)

    // Optimization profile (dynamic shapes)
    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
    for (int i = 0; i < network->getNbInputs(); i++) {
        const char* name = network->getInput(i)->getName();
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMIN,
            nvinfer1::Dims2(min_batch, min_seq));
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kOPT,
            nvinfer1::Dims2(opt_batch, opt_seq));
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMAX,
            nvinfer1::Dims2(max_batch, max_seq));
    }
    config->addOptimizationProfile(profile);

    fprintf(stderr, "[trt_compile] building engine (fp16=%d, this takes 2-5 minutes)...\n", fp16);
    nvinfer1::IHostMemory* engine_data = builder->buildSerializedNetwork(*network, *config);
    if (!engine_data) {
        fprintf(stderr, "[trt_compile] engine build FAILED\n");
        delete config;
        delete parser;
        delete network;
        delete builder;
        return -1;
    }

    std::ofstream out(engine_path, std::ios::binary);
    if (!out.is_open()) {
        fprintf(stderr, "[trt_compile] cannot open output file: %s\n", engine_path);
        delete engine_data;
        delete config;
        delete parser;
        delete network;
        delete builder;
        return -1;
    }
    out.write(reinterpret_cast<const char*>(engine_data->data()), engine_data->size());
    out.close();

    fprintf(stderr, "[trt_compile] engine saved: %s (%.1f MB)\n",
            engine_path, (double)engine_data->size() / 1e6);

    delete engine_data;
    delete config;
    delete parser;
    delete network;
    delete builder;
    return 0;
}

// Create a TRT runner from a serialized engine file.
TrtRunner* trt_create(const char* engine_path, int gpu_id, int batch_size, int seq_len, int hidden_dim) {
    cudaError_t err = cudaSetDevice(gpu_id);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaSetDevice(%d) failed: %s\n", gpu_id, cudaGetErrorString(err));
        return nullptr;
    }

    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        fprintf(stderr, "[trt_runner] cannot open engine: %s\n", engine_path);
        return nullptr;
    }
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> data(size);
    if (!file.read(data.data(), size)) {
        fprintf(stderr, "[trt_runner] cannot read engine: %s\n", engine_path);
        return nullptr;
    }
    file.close();

    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(gLogger);
    if (!runtime) {
        fprintf(stderr, "[trt_runner] failed to create runtime\n");
        return nullptr;
    }

    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(data.data(), size);
    if (!engine) {
        fprintf(stderr, "[trt_runner] failed to deserialize engine from %s\n", engine_path);
        delete runtime;
        return nullptr;
    }

    nvinfer1::IExecutionContext* context = engine->createExecutionContext();
    if (!context) {
        fprintf(stderr, "[trt_runner] failed to create execution context\n");
        delete engine;
        delete runtime;
        return nullptr;
    }

    cudaStream_t compute_stream = nullptr, copy_stream = nullptr;
    cudaEvent_t compute_done = nullptr;
    err = cudaStreamCreate(&compute_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaStreamCreate(compute) failed: %s\n", cudaGetErrorString(err));
        delete context; delete engine; delete runtime;
        return nullptr;
    }
    err = cudaStreamCreate(&copy_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaStreamCreate(copy) failed: %s\n", cudaGetErrorString(err));
        cudaStreamDestroy(compute_stream);
        delete context; delete engine; delete runtime;
        return nullptr;
    }
    err = cudaEventCreate(&compute_done);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaEventCreate failed: %s\n", cudaGetErrorString(err));
        cudaStreamDestroy(copy_stream); cudaStreamDestroy(compute_stream);
        delete context; delete engine; delete runtime;
        return nullptr;
    }

    size_t input_bytes = (size_t)batch_size * seq_len * sizeof(int64_t);
    size_t output_bytes = (size_t)batch_size * hidden_dim * sizeof(float);

    void* d_input_ids = nullptr;
    void* d_attention_mask = nullptr;
    void* d_token_type_ids = nullptr;
    void* d_output = nullptr;
    float* h_output = nullptr;

    err = cudaMalloc(&d_input_ids, input_bytes);
    if (err != cudaSuccess) goto alloc_fail;
    err = cudaMalloc(&d_attention_mask, input_bytes);
    if (err != cudaSuccess) goto alloc_fail;
    err = cudaMalloc(&d_output, output_bytes);
    if (err != cudaSuccess) goto alloc_fail;
    err = cudaMallocHost(&h_output, output_bytes);
    if (err != cudaSuccess) goto alloc_fail;

    {
        int has_token_type_ids = 0;
        for (int i = 0; i < engine->getNbIOTensors(); i++) {
            const char* tname = engine->getIOTensorName(i);
            if (strcmp(tname, "token_type_ids") == 0) {
                has_token_type_ids = 1;
                break;
            }
        }
        if (has_token_type_ids) {
            err = cudaMalloc(&d_token_type_ids, input_bytes);
            if (err != cudaSuccess) goto alloc_fail;
        }

        if (!context->setTensorAddress("input_ids", d_input_ids) ||
            !context->setTensorAddress("attention_mask", d_attention_mask) ||
            !context->setTensorAddress("sentence_embedding", d_output)) {
            fprintf(stderr, "[trt_runner] setTensorAddress failed\n");
            goto alloc_fail;
        }
        if (has_token_type_ids) {
            if (!context->setTensorAddress("token_type_ids", d_token_type_ids)) {
                fprintf(stderr, "[trt_runner] setTensorAddress(token_type_ids) failed\n");
                goto alloc_fail;
            }
        }

        nvinfer1::Dims dims;
        dims.nbDims = 2;
        dims.d[0] = batch_size;
        dims.d[1] = seq_len;
        if (!context->setInputShape("input_ids", dims) ||
            !context->setInputShape("attention_mask", dims)) {
            fprintf(stderr, "[trt_runner] setInputShape failed\n");
            goto alloc_fail;
        }
        if (has_token_type_ids) {
            if (!context->setInputShape("token_type_ids", dims)) {
                fprintf(stderr, "[trt_runner] setInputShape(token_type_ids) failed\n");
                goto alloc_fail;
            }
        }

        TrtRunner* runner = new TrtRunner();
        runner->runtime = runtime;
        runner->engine = engine;
        runner->context = context;
        runner->compute_stream = compute_stream;
        runner->copy_stream = copy_stream;
        runner->compute_done = compute_done;
        runner->d_input_ids = d_input_ids;
        runner->d_attention_mask = d_attention_mask;
        runner->d_token_type_ids = d_token_type_ids;
        runner->d_output = d_output;
        runner->h_output = h_output;
        runner->batch_size = batch_size;
        runner->seq_len = seq_len;
        runner->hidden_dim = hidden_dim;
        runner->gpu_id = gpu_id;
        runner->has_token_type_ids = has_token_type_ids;

        return runner;
    }

alloc_fail:
    fprintf(stderr, "[trt_runner] allocation failed: %s (gpu=%d, input=%zuB, output=%zuB)\n",
            cudaGetErrorString(err), gpu_id, input_bytes, output_bytes);
    if (d_input_ids) cudaFree(d_input_ids);
    if (d_attention_mask) cudaFree(d_attention_mask);
    if (d_token_type_ids) cudaFree(d_token_type_ids);
    if (d_output) cudaFree(d_output);
    if (h_output) cudaFreeHost(h_output);
    cudaEventDestroy(compute_done);
    cudaStreamDestroy(copy_stream);
    cudaStreamDestroy(compute_stream);
    delete context; delete engine; delete runtime;
    return nullptr;
}

// Run inference + async D2H copy.
int trt_infer(TrtRunner* runner, const int64_t* h_input_ids, const int64_t* h_attention_mask, const int64_t* h_token_type_ids) {
    if (!runner) return -1;
    cudaError_t set_err = cudaSetDevice(runner->gpu_id);
    if (set_err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaSetDevice(%d) failed in infer: %s\n", runner->gpu_id, cudaGetErrorString(set_err));
        return -1;
    }

    size_t input_bytes = (size_t)runner->batch_size * runner->seq_len * sizeof(int64_t);
    size_t output_bytes = (size_t)runner->batch_size * runner->hidden_dim * sizeof(float);

    cudaError_t err;
    err = cudaMemcpyAsync(runner->d_input_ids, h_input_ids, input_bytes, cudaMemcpyHostToDevice, runner->compute_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] H2D input_ids failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    err = cudaMemcpyAsync(runner->d_attention_mask, h_attention_mask, input_bytes, cudaMemcpyHostToDevice, runner->compute_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] H2D attention_mask failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    if (runner->has_token_type_ids) {
        if (h_token_type_ids) {
            err = cudaMemcpyAsync(runner->d_token_type_ids, h_token_type_ids, input_bytes, cudaMemcpyHostToDevice, runner->compute_stream);
        } else {
            err = cudaMemsetAsync(runner->d_token_type_ids, 0, input_bytes, runner->compute_stream);
        }
        if (err != cudaSuccess) {
            fprintf(stderr, "[trt_runner] H2D token_type_ids failed: %s\n", cudaGetErrorString(err));
            return -1;
        }
    }

    bool ok = runner->context->enqueueV3(runner->compute_stream);
    if (!ok) {
        fprintf(stderr, "[trt_runner] enqueueV3 failed\n");
        return -1;
    }

    err = cudaEventRecord(runner->compute_done, runner->compute_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaEventRecord failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    err = cudaStreamWaitEvent(runner->copy_stream, runner->compute_done, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaStreamWaitEvent failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    err = cudaMemcpyAsync(runner->h_output, runner->d_output, output_bytes, cudaMemcpyDeviceToHost, runner->copy_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] D2H output failed: %s\n", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

// Wait for output copy and return embeddings.
int trt_get_output(TrtRunner* runner, float* h_output) {
    if (!runner || !h_output) return -1;
    cudaSetDevice(runner->gpu_id);
    size_t output_bytes = (size_t)runner->batch_size * runner->hidden_dim * sizeof(float);

    cudaError_t err = cudaStreamSynchronize(runner->copy_stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[trt_runner] cudaStreamSynchronize failed: %s\n", cudaGetErrorString(err));
        return -1;
    }

    memcpy(h_output, runner->h_output, output_bytes);
    return 0;
}

void trt_destroy(TrtRunner* runner) {
    if (!runner) return;
    cudaFree(runner->d_input_ids);
    cudaFree(runner->d_attention_mask);
    if (runner->d_token_type_ids) cudaFree(runner->d_token_type_ids);
    cudaFree(runner->d_output);
    cudaFreeHost(runner->h_output);
    cudaEventDestroy(runner->compute_done);
    cudaStreamDestroy(runner->compute_stream);
    cudaStreamDestroy(runner->copy_stream);
    delete runner->context;
    delete runner->engine;
    delete runner->runtime;
    delete runner;
}

} // extern "C"
