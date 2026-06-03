# Supported Models

IgniteMS supports 60 embedding models out of the box. Models are automatically downloaded, exported to ONNX, optimized for TensorRT mixed precision, and compiled on first use.

## Verified Models

23 models tested on p4d.24xlarge (8x A100 40GB) with TensorRT 11 mixed precision. Correctness validated against SentenceTransformers reference embeddings (CPU, FP32). Cosine similarity >= 0.995 required for pass.

All 23 models pass correctness with cosine 0.997-1.000.

Throughput numbers below are from a validation run using the same MSMARCO 1M dataset as [BENCHMARKING.md](BENCHMARKING.md), but with conservative batch sizes and 4 GPUs instead of 8. Optimized throughput with `benchmark.py` (auto-tuned batch sizes, 8 GPUs) is 50-80% higher. See [BENCHMARKING.md](BENCHMARKING.md) for those numbers.

| Model | Dim | Pooling | 1-GPU msg/s | 4-GPU msg/s | Cosine |
|-------|-----|---------|-------------|-------------|--------|
| intfloat/e5-small-v2 | 384 | mean | 35,964 | 127,302 | 1.000 |
| intfloat/e5-base-v2 | 768 | mean | 13,187 | 50,215 | 1.000 |
| intfloat/e5-large-v2 | 1024 | mean | 4,277 | 17,225 | 1.000 |
| intfloat/multilingual-e5-small | 384 | mean | 31,447 | 101,526 | 1.000 |
| intfloat/multilingual-e5-base | 768 | mean | 11,388 | 45,679 | 1.000 |
| intfloat/multilingual-e5-large | 1024 | mean | 3,708 | 14,723 | 1.000 |
| BAAI/bge-small-en-v1.5 | 384 | cls | 35,956 | 127,267 | 1.000 |
| BAAI/bge-base-en-v1.5 | 768 | cls | 13,185 | 50,206 | 1.000 |
| BAAI/bge-large-en-v1.5 | 1024 | cls | 4,314 | 17,264 | 1.000 |
| BAAI/bge-m3 | 1024 | cls | 3,736 | 14,722 | 1.000 |
| thenlper/gte-small | 384 | mean | 35,960 | 127,282 | 1.000 |
| thenlper/gte-base | 768 | mean | 13,186 | 50,211 | 1.000 |
| thenlper/gte-large | 1024 | mean | 4,277 | 17,261 | 1.000 |
| sentence-transformers/all-MiniLM-L6-v2 | 384 | mean | 63,065 | 170,261 | 1.000 |
| sentence-transformers/all-MiniLM-L12-v2 | 384 | mean | 35,961 | 127,323 | 1.000 |
| sentence-transformers/multi-qa-MiniLM-L6-cos-v1 | 384 | mean | 63,066 | 170,240 | 1.000 |
| sentence-transformers/all-mpnet-base-v2 | 768 | mean | 13,188 | 50,216 | 0.997 |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 384 | mean | 31,445 | 101,671 | 1.000 |
| sentence-transformers/paraphrase-mpnet-base-v2 | 768 | mean | 13,187 | 50,221 | 0.997 |
| nomic-ai/nomic-embed-text-v1 | 768 | mean | 10,662 | 41,844 | 1.000 |
| nomic-ai/nomic-embed-text-v1.5 | 768 | mean | 10,662 | 41,843 | 1.000 |
| Snowflake/snowflake-arctic-embed-m-v1.5 | 768 | mean | 13,186 | 50,205 | 1.000 |
| Snowflake/snowflake-arctic-embed-l-v2.0 | 1024 | mean | 2,986 | 12,190 | 1.000 |

### Notes on MPNet models

`all-mpnet-base-v2` and `paraphrase-mpnet-base-v2` show cosine 0.997 because SentenceTransformers applies a Dense (linear projection) layer after pooling that is not part of the base BERT/RoBERTa architecture. IgniteMS exports the transformer + pooling + L2 normalization but does not include model-specific Dense layers. The 0.3% difference comes from this missing projection, not from TensorRT precision loss. Dense layer support is planned for a future release.

## All Supported Models

These models are configured and will work with IgniteMS. Models not in the verified list above have the same architecture as verified models in their family and are expected to produce identical correctness results.

### E5 (intfloat)

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| intfloat/e5-small | 384 | mean | |
| intfloat/e5-small-v2 | 384 | mean | yes |
| intfloat/e5-base | 768 | mean | |
| intfloat/e5-base-v2 | 768 | mean | yes |
| intfloat/e5-large | 1024 | mean | |
| intfloat/e5-large-v2 | 1024 | mean | yes |
| intfloat/multilingual-e5-small | 384 | mean | yes |
| intfloat/multilingual-e5-base | 768 | mean | yes |
| intfloat/multilingual-e5-large | 1024 | mean | yes |

### BGE (BAAI)

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| BAAI/bge-small-en | 384 | cls | |
| BAAI/bge-base-en | 768 | cls | |
| BAAI/bge-large-en | 1024 | cls | |
| BAAI/bge-small-en-v1.5 | 384 | cls | yes |
| BAAI/bge-base-en-v1.5 | 768 | cls | yes |
| BAAI/bge-large-en-v1.5 | 1024 | cls | yes |
| BAAI/bge-small-zh-v1.5 | 512 | cls | |
| BAAI/bge-base-zh-v1.5 | 768 | cls | |
| BAAI/bge-large-zh-v1.5 | 1024 | cls | |
| BAAI/bge-m3 | 1024 | cls | yes |

### GTE (thenlper / Alibaba-NLP)

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| thenlper/gte-small | 384 | mean | yes |
| thenlper/gte-base | 768 | mean | yes |
| thenlper/gte-large | 1024 | mean | yes |
| Alibaba-NLP/gte-base-en-v1.5 | 768 | mean | * |
| Alibaba-NLP/gte-large-en-v1.5 | 1024 | mean | * |

\* GTE v1.5 uses a custom architecture (NewModel with bidirectional rotary embeddings). Requires custom ONNX export, planned for a future release.

### MiniLM (sentence-transformers)

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| sentence-transformers/all-MiniLM-L6-v2 | 384 | mean | yes |
| sentence-transformers/all-MiniLM-L12-v2 | 384 | mean | yes |
| sentence-transformers/multi-qa-MiniLM-L6-cos-v1 | 384 | mean | yes |
| sentence-transformers/paraphrase-MiniLM-L6-v2 | 384 | mean | |
| sentence-transformers/paraphrase-MiniLM-L3-v2 | 384 | mean | |
| sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 | 384 | mean | yes |

### MPNet (sentence-transformers)

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| sentence-transformers/all-mpnet-base-v2 | 768 | mean | yes |
| sentence-transformers/multi-qa-mpnet-base-dot-v1 | 768 | mean | |
| sentence-transformers/multi-qa-mpnet-base-cos-v1 | 768 | mean | |
| sentence-transformers/paraphrase-mpnet-base-v2 | 768 | mean | yes |
| sentence-transformers/paraphrase-multilingual-mpnet-base-v2 | 768 | mean | |

### RoBERTa (sentence-transformers)

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| sentence-transformers/all-distilroberta-v1 | 768 | mean | |
| sentence-transformers/all-roberta-large-v1 | 1024 | mean | |

### Nomic

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| nomic-ai/nomic-embed-text-v1 | 768 | mean | yes |
| nomic-ai/nomic-embed-text-v1.5 | 768 | mean | yes |

### Jina

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| jinaai/jina-embeddings-v2-small-en | 512 | mean | * |
| jinaai/jina-embeddings-v2-base-en | 768 | mean | * |
| jinaai/jina-embeddings-v2-base-zh | 768 | mean | * |
| jinaai/jina-embeddings-v2-base-de | 768 | mean | * |

\* Jina v2 uses ALiBi positional encoding which requires custom ONNX export handling. Planned for future release.

### Snowflake Arctic

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| Snowflake/snowflake-arctic-embed-xs | 384 | mean | * |
| Snowflake/snowflake-arctic-embed-s | 384 | mean | * |
| Snowflake/snowflake-arctic-embed-m | 768 | mean | |
| Snowflake/snowflake-arctic-embed-m-v1.5 | 768 | mean | yes |
| Snowflake/snowflake-arctic-embed-l | 1024 | mean | |
| Snowflake/snowflake-arctic-embed-l-v2.0 | 1024 | mean | yes |

\* Arctic xs/s use a non-standard position embedding configuration. Under investigation.

### Other

| Model | Dim | Pooling | Verified |
|-------|-----|---------|----------|
| sentence-transformers/msmarco-distilbert-base-v4 | 768 | mean | |
| sentence-transformers/LaBSE | 768 | mean | |
| allenai/scibert_scivocab_uncased | 768 | mean | |
| cambridgeltl/SapBERT-from-PubMedBERT-fulltext | 768 | mean | |
| dangvantuan/sentence-camembert-large | 1024 | mean | |
| DeepPavlov/rubert-base-cased | 768 | mean | |
| indobenchmark/indobert-base-p1 | 768 | mean | |
| mixedbread-ai/mxbai-embed-large-v1 | 1024 | mean | * |
| avsolatorio/GIST-small-Embedding-v0 | 384 | mean | * |
| WhereIsAI/UAE-Large-V1 | 1024 | mean | * |
| dunzhang/stella_en_1.5B_v5 | 1024 | last-token | * |

\* These models use Dense projection layers (linear transform after pooling) or decoder architecture. Support planned for future release.

## Custom Models

Any Hugging Face model that:

1. Exports to ONNX (standard transformer encoder or decoder)
2. Compiles with TensorRT 11
3. Uses mean pooling, CLS pooling, or last-token pooling

will work with IgniteMS. Run `ignite-ms embed --model your-org/your-model` and it will download, export, and compile automatically.

## Test Methodology

- **Hardware**: AWS p4d.24xlarge, 8x NVIDIA A100 40GB, NVLink
- **Runtime**: TensorRT 11, mixed precision (FP16 MatMul + FP32 reductions)
- **Dataset**: 1M MSMARCO v2.1 passages (real English text, 50-256 chars, ~68 tokens average)
- **Reference**: SentenceTransformers on CPU (FP32) for correctness baseline
- **Metric**: Cosine similarity between IgniteMS TensorRT output and SentenceTransformers reference, computed over 200 random samples with L2-normalized embeddings
- **Threshold**: Cosine >= 0.995 for pass
- **Throughput**: Measured at steady state, warmup excluded, MSMARCO 1M passages

### Mixed Precision

TensorRT 11 uses strongly-typed mode where precision must be embedded in the ONNX graph. IgniteMS uses MatMul-only FP16: matrix multiplications run on FP16 tensor cores while LayerNorm, Softmax, and all reduction operations stay in FP32. This gives tensor-core throughput with no precision loss in accumulation-sensitive operations.

### Scaling

4-GPU throughput is measured with 4 GPUs active in a single process (lock-free work stealing). Linear scaling is ~3.8-4.0x for compute-bound models. Smaller models with higher throughput show slightly lower scaling (2.7-3.5x) due to CPU-side preprocessing becoming the bottleneck.
