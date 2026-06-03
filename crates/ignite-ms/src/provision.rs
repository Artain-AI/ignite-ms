//! Model provisioning — fully automated model setup on first use.
//!
//! Given a model name (e.g. "intfloat/multilingual-e5-small"), handles:
//!   1. Install Python dependencies (onnx, numpy, tokenizers)
//!   2. Download tokenizer.json + config.json + raw ONNX in parallel
//!   3. Append pooling (mean or last-token) + L2-norm to ONNX graph (Python subprocess)
//!   4. Build vocab cache from tokenizer (parallel with ONNX export)
//!   5. Cache everything locally

use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Instant;

use crate::error::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    Mean,
    Cls,
    LastToken,
}

struct ModelInfo {
    hf_repo: &'static str,
    hf_revision: &'static str,
    onnx_repo: &'static str,
    onnx_revision: &'static str,
    onnx_path: &'static str,
    onnx_data_path: Option<&'static str>,
    hidden_dim: usize,
    pooling: Pooling,
}

fn resolve_model_info(model: &str) -> Option<ModelInfo> {
    match model {
        // ── E5 family (intfloat/Microsoft) ──────────────────────────────
        "intfloat/multilingual-e5-small" => Some(ModelInfo {
            hf_repo: "intfloat/multilingual-e5-small",
            hf_revision: "614241f622f53c4eeff9890bdc4f31cfecc418b3",
            onnx_repo: "Xenova/multilingual-e5-small",
            onnx_revision: "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "intfloat/multilingual-e5-base" => Some(ModelInfo {
            hf_repo: "intfloat/multilingual-e5-base",
            hf_revision: "d128750597153bb5987e10b1c3493a34e5a4502a",
            onnx_repo: "Xenova/multilingual-e5-base",
            onnx_revision: "1ec9243030a27d1a115d5c340572074c125b58b2",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "intfloat/multilingual-e5-large" => Some(ModelInfo {
            hf_repo: "intfloat/multilingual-e5-large",
            hf_revision: "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
            onnx_repo: "Xenova/multilingual-e5-large",
            onnx_revision: "00fc3aeb3dbb95842de2ac1961d33c6319acf57b",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: Some("onnx/model.onnx_data"),
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),
        "intfloat/e5-small-v2" => Some(ModelInfo {
            hf_repo: "intfloat/e5-small-v2",
            hf_revision: "ffb93f3bd4047442299a41ebb6fa998a38507c52",
            onnx_repo: "Xenova/e5-small-v2",
            onnx_revision: "02af79985278377e65c724a76275707cb0333c70",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "intfloat/e5-base-v2" => Some(ModelInfo {
            hf_repo: "intfloat/e5-base-v2",
            hf_revision: "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
            onnx_repo: "Xenova/e5-base-v2",
            onnx_revision: "21f8d0e36fdfe76e6a023802dfb293fc6d750ad1",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "intfloat/e5-large-v2" => Some(ModelInfo {
            hf_repo: "intfloat/e5-large-v2",
            hf_revision: "f169b11e22de13617baa190a028a32f3493550b6",
            onnx_repo: "Xenova/e5-large-v2",
            onnx_revision: "840fd2207f68e253697ed85392a482ff7657ad11",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        // ── E5 family legacy (v1) ───────────────────────────────────────
        "intfloat/e5-small" => Some(ModelInfo {
            hf_repo: "intfloat/e5-small",
            hf_revision: "e272f3049e853b47cb5ca3952268c6662abda68f",
            onnx_repo: "Xenova/e5-small",
            onnx_revision: "187c94e2bbba8ee402fcfcd260acb775a13bd874",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "intfloat/e5-base" => Some(ModelInfo {
            hf_repo: "intfloat/e5-base",
            hf_revision: "b533fe4636f4a2507c08ddab40644d20b0006d6a",
            onnx_repo: "Xenova/e5-base",
            onnx_revision: "593fcfd526a6d93989894beba0afc8eace95650c",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "intfloat/e5-large" => Some(ModelInfo {
            hf_repo: "intfloat/e5-large",
            hf_revision: "4dc6d853a804b9c8886ede6dda8a073b7dc08a81",
            onnx_repo: "Xenova/e5-large",
            onnx_revision: "39e8f6be1ee3f44d502c76f575403d0eb1ad6d40",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        // ── BGE family (BAAI) — CLS pooling (first token) ────────────────
        "BAAI/bge-small-en" => Some(ModelInfo {
            hf_repo: "BAAI/bge-small-en",
            hf_revision: "2275a7bdee235e9b4f01fa73aa60d3311983cfea",
            onnx_repo: "Xenova/bge-small-en",
            onnx_revision: "d0856e56dae1b20103291c4059cc41e13431b7fa",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-base-en" => Some(ModelInfo {
            hf_repo: "BAAI/bge-base-en",
            hf_revision: "b737bf5dcc6ee8bdc530531266b4804a5d77b5d8",
            onnx_repo: "Xenova/bge-base-en",
            onnx_revision: "1723279469a8ba2afaa7b8c5e1283fe32b4c4707",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-large-en" => Some(ModelInfo {
            hf_repo: "BAAI/bge-large-en",
            hf_revision: "abe7d9d814b775ca171121fb03f394dc42974275",
            onnx_repo: "Xenova/bge-large-en",
            onnx_revision: "3b6508dcf687ea8626abbf670b4c21b58d9891f9",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-small-en-v1.5" => Some(ModelInfo {
            hf_repo: "BAAI/bge-small-en-v1.5",
            hf_revision: "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            onnx_repo: "Xenova/bge-small-en-v1.5",
            onnx_revision: "ea104dacec62c0de699686887e3f920caeb4f3e3",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-base-en-v1.5" => Some(ModelInfo {
            hf_repo: "BAAI/bge-base-en-v1.5",
            hf_revision: "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
            onnx_repo: "Xenova/bge-base-en-v1.5",
            onnx_revision: "4d6cd88e18e51a5e020c2c305726d76ada9c03cf",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-large-en-v1.5" => Some(ModelInfo {
            hf_repo: "BAAI/bge-large-en-v1.5",
            hf_revision: "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
            onnx_repo: "Xenova/bge-large-en-v1.5",
            onnx_revision: "dfeef6070b90658e1b391a6940efdb0925c1de6f",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-small-zh-v1.5" => Some(ModelInfo {
            hf_repo: "BAAI/bge-small-zh-v1.5",
            hf_revision: "7999e1d3359715c523056ef9478215996d62a620",
            onnx_repo: "Xenova/bge-small-zh-v1.5",
            onnx_revision: "75c43b069aac4d136ba6bc1122f995fedcfd2781",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 512,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-base-zh-v1.5" => Some(ModelInfo {
            hf_repo: "BAAI/bge-base-zh-v1.5",
            hf_revision: "f03589ceff5aac7111bd60cfc7d497ca17ecac65",
            onnx_repo: "Xenova/bge-base-zh-v1.5",
            onnx_revision: "71e50dc531959f9e04ebf190ea25b00261a0a186",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-large-zh-v1.5" => Some(ModelInfo {
            hf_repo: "BAAI/bge-large-zh-v1.5",
            hf_revision: "79e7739b6ab944e86d6171e44d24c997fc1e0116",
            onnx_repo: "Xenova/bge-large-zh-v1.5",
            onnx_revision: "a48549b3259a6165364f226599cd91f39923d5d5",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Cls,
        }),
        "BAAI/bge-m3" => Some(ModelInfo {
            hf_repo: "BAAI/bge-m3",
            hf_revision: "5617a9f61b028005a4858fdac845db406aefb181",
            onnx_repo: "Xenova/bge-m3",
            onnx_revision: "4de13258303883538bd53b696b452bf8099f0858",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: Some("onnx/model.onnx_data"),
            hidden_dim: 1024,
            pooling: Pooling::Cls,
        }),

        // ── GTE family (thenlper/Alibaba) ───────────────────────────────
        "thenlper/gte-small" => Some(ModelInfo {
            hf_repo: "thenlper/gte-small",
            hf_revision: "17e1f347d17fe144873b1201da91788898c639cd",
            onnx_repo: "Xenova/gte-small",
            onnx_revision: "5927d1727bb12db490052a1b33265ad78058de08",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "thenlper/gte-base" => Some(ModelInfo {
            hf_repo: "thenlper/gte-base",
            hf_revision: "c078288308d8dee004ab72c6191778064285ec0c",
            onnx_repo: "Xenova/gte-base",
            onnx_revision: "ffdeea73386c8c0f73931ebed6878aa715eca7d3",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "thenlper/gte-large" => Some(ModelInfo {
            hf_repo: "thenlper/gte-large",
            hf_revision: "4bef63f39fcc5e2d6b0aae83089f307af4970164",
            onnx_repo: "Xenova/gte-large",
            onnx_revision: "06a8d51d496ebe830042b7323a904b4da81ac500",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        // ── MiniLM family (sentence-transformers) ───────────────────────
        "sentence-transformers/all-MiniLM-L6-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/all-MiniLM-L6-v2",
            hf_revision: "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
            onnx_repo: "Xenova/all-MiniLM-L6-v2",
            onnx_revision: "751bff37182d3f1213fa05d7196b954e230abad9",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/all-MiniLM-L12-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/all-MiniLM-L12-v2",
            hf_revision: "a50ef00143b4d5391434df20ae11632588ac25be",
            onnx_repo: "Xenova/all-MiniLM-L12-v2",
            onnx_revision: "beeb2e4b69e95f188a15cc2e90d09fd035dac229",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/multi-qa-MiniLM-L6-cos-v1" => Some(ModelInfo {
            hf_repo: "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
            hf_revision: "b207367332321f8e44f96e224ef15bc607f4dbf0",
            onnx_repo: "Xenova/multi-qa-MiniLM-L6-cos-v1",
            onnx_revision: "3c96c1df3fec9a98a5de76e80877c8bec18498f6",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/paraphrase-MiniLM-L6-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/paraphrase-MiniLM-L6-v2",
            hf_revision: "c9a2bfebc254878aee8c3aca9e6844d5bbb102d1",
            onnx_repo: "Xenova/paraphrase-MiniLM-L6-v2",
            onnx_revision: "2bb9dc00941ae0b65da96d5dd95d4a4564161858",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/paraphrase-MiniLM-L3-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/paraphrase-MiniLM-L3-v2",
            hf_revision: "4ca70771034acceecb2e72475f72050fcdde4ddc",
            onnx_repo: "Xenova/paraphrase-MiniLM-L3-v2",
            onnx_revision: "4b544e74dfc3256b2b56849ea5d7064fee1ac846",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            hf_revision: "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
            onnx_repo: "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
            onnx_revision: "2c4055b12046f11709e9df2c122e59ffbdc2f900",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),

        // ── MPNet family (sentence-transformers) ────────────────────────
        "sentence-transformers/all-mpnet-base-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/all-mpnet-base-v2",
            hf_revision: "e8c3b32edf5434bc2275fc9bab85f82640a19130",
            onnx_repo: "Xenova/all-mpnet-base-v2",
            onnx_revision: "e086c5e0b3a57b0ce46dd6d9c0662948860b35f3",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/multi-qa-mpnet-base-dot-v1" => Some(ModelInfo {
            hf_repo: "sentence-transformers/multi-qa-mpnet-base-dot-v1",
            hf_revision: "17997f24dca0df1a4fed68894fb0e1e133e60482",
            onnx_repo: "Xenova/multi-qa-mpnet-base-dot-v1",
            onnx_revision: "24f038d7d7a487902c7d1430c9fae500bf2af4f5",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
            hf_revision: "4328cf26390c98c5e3c738b4460a05b95f4911f5",
            onnx_repo: "Xenova/paraphrase-multilingual-mpnet-base-v2",
            onnx_revision: "e5d116277351513fd260955ece953ecddde7046e",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        "sentence-transformers/multi-qa-mpnet-base-cos-v1" => Some(ModelInfo {
            hf_repo: "sentence-transformers/multi-qa-mpnet-base-cos-v1",
            hf_revision: "d51b22a1dfa8184e9258074e56e2875e50612dca",
            onnx_repo: "Xenova/multi-qa-mpnet-base-cos-v1",
            onnx_revision: "342c63cb07c8b4f462b14318f1cdbc626d84faeb",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "sentence-transformers/paraphrase-mpnet-base-v2" => Some(ModelInfo {
            hf_repo: "sentence-transformers/paraphrase-mpnet-base-v2",
            hf_revision: "6cc9279c672dc57f94445ef259b28a1b736fec8f",
            onnx_repo: "Xenova/paraphrase-mpnet-base-v2",
            onnx_revision: "c90a3e18aeef047469aebb51383c79146983f2bd",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── RoBERTa family ──────────────────────────────────────────────
        "sentence-transformers/all-roberta-large-v1" => Some(ModelInfo {
            hf_repo: "sentence-transformers/all-roberta-large-v1",
            hf_revision: "cf74d8acd4f198de950bf004b262e6accfed5d2c",
            onnx_repo: "Xenova/all-roberta-large-v1",
            onnx_revision: "efdd5601913929eff41d28b374b85afbad4595f7",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        // ── Nomic family ────────────────────────────────────────────────
        "nomic-ai/nomic-embed-text-v1" => Some(ModelInfo {
            hf_repo: "nomic-ai/nomic-embed-text-v1",
            hf_revision: "3ac47f125a41961d13b397d0332866be2f9152e1",
            onnx_repo: "Xenova/nomic-embed-text-v1",
            onnx_revision: "2f98ed5b9768f159d9cc55782f2e867abbc8d6ac",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "nomic-ai/nomic-embed-text-v1.5" => Some(ModelInfo {
            hf_repo: "nomic-ai/nomic-embed-text-v1.5",
            hf_revision: "e9b6763023c676ca8431644204f50c2b100d9aab",
            onnx_repo: "nomic-ai/nomic-embed-text-v1.5",
            onnx_revision: "e9b6763023c676ca8431644204f50c2b100d9aab",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── Jina family ─────────────────────────────────────────────────
        "jinaai/jina-embeddings-v2-small-en" => Some(ModelInfo {
            hf_repo: "jinaai/jina-embeddings-v2-small-en",
            hf_revision: "44e7d1d6caec8c883c2d4b207588504d519788d0",
            onnx_repo: "Xenova/jina-embeddings-v2-small-en",
            onnx_revision: "523cadcb9c2e71c7153fc46016e1fe79acb4f58f",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 512,
            pooling: Pooling::Mean,
        }),
        "jinaai/jina-embeddings-v2-base-en" => Some(ModelInfo {
            hf_repo: "jinaai/jina-embeddings-v2-base-en",
            hf_revision: "322d4d7e2f35e84137961a65af894fda0385eb7a",
            onnx_repo: "Xenova/jina-embeddings-v2-base-en",
            onnx_revision: "459a733e015d7c72b678de3611fc444a7853168a",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        "jinaai/jina-embeddings-v2-base-zh" => Some(ModelInfo {
            hf_repo: "jinaai/jina-embeddings-v2-base-zh",
            hf_revision: "c1ff9086a89a1123d7b5eff58055a665db4fb4b9",
            onnx_repo: "Xenova/jina-embeddings-v2-base-zh",
            onnx_revision: "7cb68f86f20ff10431b272eb2142f242d911ab5f",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "jinaai/jina-embeddings-v2-base-de" => Some(ModelInfo {
            hf_repo: "jinaai/jina-embeddings-v2-base-de",
            hf_revision: "3f9eede875721714945b6a99a3198299243cf2be",
            onnx_repo: "Xenova/jina-embeddings-v2-base-de",
            onnx_revision: "5047760c869fe5c65300102899416522fc8ff759",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── DistilBERT family ───────────────────────────────────────────
        "sentence-transformers/msmarco-distilbert-base-v4" => Some(ModelInfo {
            hf_repo: "sentence-transformers/msmarco-distilbert-base-v4",
            hf_revision: "b2f66c95aba1481a880479165582020c2b9b64d7",
            onnx_repo: "Xenova/msmarco-distilbert-base-v4",
            onnx_revision: "1321dc49c208ccd67a0790887870d535804bb19e",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── RoBERTa family ──────────────────────────────────────────────
        "sentence-transformers/all-distilroberta-v1" => Some(ModelInfo {
            hf_repo: "sentence-transformers/all-distilroberta-v1",
            hf_revision: "842eaed40bee4d61673a81c92d5689a8fed7a09f",
            onnx_repo: "Xenova/all-distilroberta-v1",
            onnx_revision: "ec9ff86a739615b7bd0ad4aa63441d6a0f7478e8",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── LaBSE (Google, multilingual 109 languages) ──────────────────
        "sentence-transformers/LaBSE" => Some(ModelInfo {
            hf_repo: "sentence-transformers/LaBSE",
            hf_revision: "836121a0533e5664b21c7aacc5d22951f2b8b25b",
            onnx_repo: "Xenova/LaBSE",
            onnx_revision: "147002d501fc76ecd313c631999ea796520fea74",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── GIST (improved MiniLM) ─────────────────────────────────────
        "avsolatorio/GIST-small-Embedding-v0" => Some(ModelInfo {
            hf_repo: "avsolatorio/GIST-small-Embedding-v0",
            hf_revision: "75e62fd210b9fde790430e0b2f040b0b00a021b1",
            onnx_repo: "Xenova/GIST-small-Embedding-v0",
            onnx_revision: "197bb9eed26a404644104cbd65251c2402677493",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),

        // ── UAE (WhereIsAI, was #1 MTEB) ────────────────────────────────
        "WhereIsAI/UAE-Large-V1" => Some(ModelInfo {
            hf_repo: "WhereIsAI/UAE-Large-V1",
            hf_revision: "9c9b2c999b3350cfb3171ed429320668e39b00b8",
            onnx_repo: "Xenova/UAE-Large-V1",
            onnx_revision: "3f113158eb118eb513f3e1a737513ab6e35d25fb",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        // ── mxbai (mixedbread-ai) ────────────────────────────────────────
        "mixedbread-ai/mxbai-embed-large-v1" => Some(ModelInfo {
            hf_repo: "mixedbread-ai/mxbai-embed-large-v1",
            hf_revision: "b33106f585b9ce46904ad7443a3b52b7a63e231c",
            onnx_repo: "mixedbread-ai/mxbai-embed-large-v1",
            onnx_revision: "b33106f585b9ce46904ad7443a3b52b7a63e231c",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        // ── Snowflake Arctic Embed family ───────────────────────────────
        "Snowflake/snowflake-arctic-embed-xs" => Some(ModelInfo {
            hf_repo: "Snowflake/snowflake-arctic-embed-xs",
            hf_revision: "d8c86521100d3556476a063fc2342036d45c106f",
            onnx_repo: "Snowflake/snowflake-arctic-embed-xs",
            onnx_revision: "d8c86521100d3556476a063fc2342036d45c106f",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "Snowflake/snowflake-arctic-embed-s" => Some(ModelInfo {
            hf_repo: "Snowflake/snowflake-arctic-embed-s",
            hf_revision: "e596f507467533e48a2e17c007f0e1dacc837b33",
            onnx_repo: "Snowflake/snowflake-arctic-embed-s",
            onnx_revision: "e596f507467533e48a2e17c007f0e1dacc837b33",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 384,
            pooling: Pooling::Mean,
        }),
        "Snowflake/snowflake-arctic-embed-m" => Some(ModelInfo {
            hf_repo: "Snowflake/snowflake-arctic-embed-m",
            hf_revision: "fc74610d18462d218e312aa986ec5c8a75a98152",
            onnx_repo: "Snowflake/snowflake-arctic-embed-m",
            onnx_revision: "fc74610d18462d218e312aa986ec5c8a75a98152",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "Snowflake/snowflake-arctic-embed-m-v1.5" => Some(ModelInfo {
            hf_repo: "Snowflake/snowflake-arctic-embed-m-v1.5",
            hf_revision: "e58a8f756156a1293d763f17e3aae643474e9b8a",
            onnx_repo: "Snowflake/snowflake-arctic-embed-m-v1.5",
            onnx_revision: "e58a8f756156a1293d763f17e3aae643474e9b8a",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "Snowflake/snowflake-arctic-embed-l" => Some(ModelInfo {
            hf_repo: "Snowflake/snowflake-arctic-embed-l",
            hf_revision: "d8fb21ca8d905d2832ee8b96c894d3298964346b",
            onnx_repo: "Snowflake/snowflake-arctic-embed-l",
            onnx_revision: "d8fb21ca8d905d2832ee8b96c894d3298964346b",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),
        "Snowflake/snowflake-arctic-embed-l-v2.0" => Some(ModelInfo {
            hf_repo: "Snowflake/snowflake-arctic-embed-l-v2.0",
            hf_revision: "ac6544c8a46e00af67e330e85a9028c66b8cfd9a",
            onnx_repo: "Snowflake/snowflake-arctic-embed-l-v2.0",
            onnx_revision: "ac6544c8a46e00af67e330e85a9028c66b8cfd9a",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: Some("onnx/model.onnx_data"),
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        // ── GTE v1.5 encoder (Alibaba-NLP) ──────────────────────────────
        "Alibaba-NLP/gte-large-en-v1.5" => Some(ModelInfo {
            hf_repo: "Alibaba-NLP/gte-large-en-v1.5",
            hf_revision: "104333d6af6f97649377c2afbde10a7704870c7b",
            onnx_repo: "Alibaba-NLP/gte-large-en-v1.5",
            onnx_revision: "104333d6af6f97649377c2afbde10a7704870c7b",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),
        "Alibaba-NLP/gte-base-en-v1.5" => Some(ModelInfo {
            hf_repo: "Alibaba-NLP/gte-base-en-v1.5",
            hf_revision: "a829fd0e060bb84554da0dfd354d0de0f7712b7f",
            onnx_repo: "Alibaba-NLP/gte-base-en-v1.5",
            onnx_revision: "a829fd0e060bb84554da0dfd354d0de0f7712b7f",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── Domain-specific ─────────────────────────────────────────────
        "allenai/scibert_scivocab_uncased" => Some(ModelInfo {
            hf_repo: "allenai/scibert_scivocab_uncased",
            hf_revision: "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1",
            onnx_repo: "Xenova/scibert_scivocab_uncased",
            onnx_revision: "83643d036fdc8508c45c5825fb77c6e2b56e2e65",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "cambridgeltl/SapBERT-from-PubMedBERT-fulltext" => Some(ModelInfo {
            hf_repo: "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
            hf_revision: "090663c3ae57bf35ffe4d0d468a2a88d03051a4d",
            onnx_repo: "Xenova/SapBERT-from-PubMedBERT-fulltext",
            onnx_revision: "84f14c64141bd096a5101e444ab8f20ddc88fe0d",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── Language-specific ───────────────────────────────────────────
        "dangvantuan/sentence-camembert-large" => Some(ModelInfo {
            hf_repo: "dangvantuan/sentence-camembert-large",
            hf_revision: "1f111fd01a1c8595a4e8478775d740ab03279507",
            onnx_repo: "Xenova/sentence-camembert-large",
            onnx_revision: "49ead3fb3e68e298b44feeae3848a79bb9a592fb",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),
        "DeepPavlov/rubert-base-cased" => Some(ModelInfo {
            hf_repo: "DeepPavlov/rubert-base-cased",
            hf_revision: "4036cab694767a299f2b9e6492909664d9414229",
            onnx_repo: "Xenova/rubert-base-cased",
            onnx_revision: "f1dfa37e92e13a8e484321880848c5b4de9720f0",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),
        "indobenchmark/indobert-base-p1" => Some(ModelInfo {
            hf_repo: "indobenchmark/indobert-base-p1",
            hf_revision: "c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2",
            onnx_repo: "Xenova/indobert-base-p1",
            onnx_revision: "42d784f43ddf26edeacf1456ae076ef10a042d9c",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: None,
            hidden_dim: 768,
            pooling: Pooling::Mean,
        }),

        // ── Decoder-based embedding models ─────────────────────────────────
        "dunzhang/stella_en_1.5B_v5" => Some(ModelInfo {
            hf_repo: "dunzhang/stella_en_1.5B_v5",
            hf_revision: "7817065102fd9e1b031fe874e910c01f40b2f001",
            onnx_repo: "dunzhang/stella_en_1.5B_v5",
            onnx_revision: "7817065102fd9e1b031fe874e910c01f40b2f001",
            onnx_path: "onnx/model.onnx",
            onnx_data_path: Some("onnx/model.onnx_data"),
            hidden_dim: 1024,
            pooling: Pooling::Mean,
        }),

        _ => None,
    }
}

const SUPPORTED_MODELS: &[&str] = &[
    // E5 family
    "intfloat/multilingual-e5-small",
    "intfloat/multilingual-e5-base",
    "intfloat/multilingual-e5-large",
    "intfloat/e5-small-v2",
    "intfloat/e5-base-v2",
    "intfloat/e5-large-v2",
    "intfloat/e5-small",
    "intfloat/e5-base",
    "intfloat/e5-large",
    // BGE family
    "BAAI/bge-small-en",
    "BAAI/bge-base-en",
    "BAAI/bge-large-en",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "BAAI/bge-small-zh-v1.5",
    "BAAI/bge-base-zh-v1.5",
    "BAAI/bge-large-zh-v1.5",
    "BAAI/bge-m3",
    // GTE family
    "thenlper/gte-small",
    "thenlper/gte-base",
    "thenlper/gte-large",
    // MiniLM family
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-MiniLM-L12-v2",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "sentence-transformers/paraphrase-MiniLM-L6-v2",
    "sentence-transformers/paraphrase-MiniLM-L3-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    // MPNet family
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/multi-qa-mpnet-base-dot-v1",
    "sentence-transformers/multi-qa-mpnet-base-cos-v1",
    "sentence-transformers/paraphrase-mpnet-base-v2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    // RoBERTa
    "sentence-transformers/all-distilroberta-v1",
    "sentence-transformers/all-roberta-large-v1",
    // Nomic
    "nomic-ai/nomic-embed-text-v1",
    "nomic-ai/nomic-embed-text-v1.5",
    // Jina
    "jinaai/jina-embeddings-v2-small-en",
    "jinaai/jina-embeddings-v2-base-en",
    "jinaai/jina-embeddings-v2-base-zh",
    "jinaai/jina-embeddings-v2-base-de",
    // DistilBERT
    "sentence-transformers/msmarco-distilbert-base-v4",
    // Multilingual
    "sentence-transformers/LaBSE",
    // Domain-specific
    "allenai/scibert_scivocab_uncased",
    "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    // Language-specific
    "dangvantuan/sentence-camembert-large",
    "DeepPavlov/rubert-base-cased",
    "indobenchmark/indobert-base-p1",
    // mxbai
    "mixedbread-ai/mxbai-embed-large-v1",
    // Snowflake Arctic
    "Snowflake/snowflake-arctic-embed-xs",
    "Snowflake/snowflake-arctic-embed-s",
    "Snowflake/snowflake-arctic-embed-m",
    "Snowflake/snowflake-arctic-embed-m-v1.5",
    "Snowflake/snowflake-arctic-embed-l",
    "Snowflake/snowflake-arctic-embed-l-v2.0",
    // GTE v1.5 encoder
    "Alibaba-NLP/gte-large-en-v1.5",
    "Alibaba-NLP/gte-base-en-v1.5",
    // Other
    "avsolatorio/GIST-small-Embedding-v0",
    "WhereIsAI/UAE-Large-V1",
    // Decoder-based embedding models
    "dunzhang/stella_en_1.5B_v5",
];

pub fn supported_model_count() -> usize {
    SUPPORTED_MODELS.len()
}

pub fn list_supported_models() -> &'static [&'static str] {
    SUPPORTED_MODELS
}

fn is_nonempty_file(path: &Path) -> bool {
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

fn find_python() -> Result<String, Error> {
    // Respect explicit override
    if let Ok(py) = std::env::var("PYTHON") {
        return Ok(py);
    }
    for candidate in [
        "python3",
        "python3.12",
        "python3.11",
        "python3.10",
        "python",
    ] {
        let ok = Command::new(candidate)
            .args(["--version"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            // Verify pip is available
            let has_pip = Command::new(candidate)
                .args(["-m", "pip", "--version"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            if has_pip {
                return Ok(candidate.to_string());
            }
        }
    }
    Err(Error::Model(
        "python3 with pip not found. Install Python 3.10+ with pip, or set PYTHON env var.".into(),
    ))
}

/// Ensure model files exist locally. Downloads and exports if missing.
pub fn ensure_model(model: &str, cache_dir: &Path) -> Result<PathBuf, Error> {
    let model_dir = cache_dir.join(model.replace('/', "--"));
    std::fs::create_dir_all(&model_dir)?;

    // Already provisioned?
    if is_nonempty_file(&model_dir.join("model.onnx"))
        && is_nonempty_file(&model_dir.join("tokenizer.json"))
        && is_nonempty_file(&model_dir.join("config.json"))
        && is_nonempty_file(&model_dir.join("vocab_cache.bin"))
    {
        eprintln!(
            "[provision] model '{}' cached at {}",
            model,
            model_dir.display()
        );
        return Ok(model_dir);
    }

    let info = resolve_model_info(model).ok_or_else(|| {
        Error::Model(format!(
            "unknown model '{}'. Run with --list-models to see all {} supported models.",
            model,
            supported_model_count()
        ))
    })?;

    let t_start = Instant::now();
    eprintln!("[provision] setting up model '{}'...", model);

    let python = find_python()?;
    eprintln!("[provision]   using python: {}", python);

    // Install Python dependencies (idempotent, ~2s if already present)
    ensure_python_deps(&python)?;
    eprintln!(
        "[provision]   python deps ready ({:.1}s)",
        t_start.elapsed().as_secs_f64()
    );

    // Download all files in parallel
    let t_dl = Instant::now();
    let tok_dest = model_dir.join("tokenizer.json");
    let cfg_dest = model_dir.join("config.json");
    let raw_onnx = model_dir.join("model_raw.onnx");

    let hf_repo = info.hf_repo.to_string();
    let hf_revision = info.hf_revision.to_string();
    let onnx_repo = info.onnx_repo.to_string();
    let onnx_revision = info.onnx_revision.to_string();
    let onnx_path = info.onnx_path.to_string();
    let onnx_data_path = info.onnx_data_path.map(|s| s.to_string());

    let tok_dest_c = tok_dest.clone();
    let hf_repo_c = hf_repo.clone();
    let hf_revision_c = hf_revision.clone();
    let h_tok = thread::spawn(move || {
        download_hf_file(&hf_repo_c, &hf_revision_c, "tokenizer.json", &tok_dest_c)
    });

    let cfg_dest_c = cfg_dest.clone();
    let hf_repo_c2 = hf_repo.clone();
    let hf_revision_c2 = hf_revision.clone();
    let h_cfg = thread::spawn(move || {
        download_hf_file(&hf_repo_c2, &hf_revision_c2, "config.json", &cfg_dest_c)
    });

    let raw_onnx_c = raw_onnx.clone();
    let onnx_repo_c = onnx_repo.clone();
    let onnx_revision_c = onnx_revision.clone();
    let h_onnx = thread::spawn(move || {
        download_hf_file(&onnx_repo_c, &onnx_revision_c, &onnx_path, &raw_onnx_c)
    });

    let h_onnx_data = onnx_data_path.map(|data_path| {
        let dest = model_dir.join("model.onnx_data");
        let repo = onnx_repo.clone();
        let rev = onnx_revision.clone();
        thread::spawn(move || download_hf_file(&repo, &rev, &data_path, &dest))
    });

    h_tok
        .join()
        .map_err(|_| Error::Model("tokenizer download thread panicked".into()))??;
    h_cfg
        .join()
        .map_err(|_| Error::Model("config download thread panicked".into()))??;
    h_onnx
        .join()
        .map_err(|_| Error::Model("ONNX download thread panicked".into()))??;
    if let Some(h) = h_onnx_data {
        h.join()
            .map_err(|_| Error::Model("ONNX data download thread panicked".into()))??;
    }
    eprintln!(
        "[provision]   downloads complete ({:.1}s)",
        t_dl.elapsed().as_secs_f64()
    );

    // Run ONNX export and vocab cache build in parallel
    let t_proc = Instant::now();
    let final_onnx = model_dir.join("model.onnx");
    let vocab_out = model_dir.join("vocab_cache.bin");

    let raw_onnx_c2 = raw_onnx.clone();
    let final_onnx_c = final_onnx.clone();
    let hidden_dim = info.hidden_dim;
    let pooling = info.pooling;
    let python_c = python.clone();
    let h_export = thread::spawn(move || {
        export_with_pooling(&python_c, &raw_onnx_c2, &final_onnx_c, hidden_dim, pooling)
    });

    let tok_for_cache = tok_dest.clone();
    let python_c2 = python.clone();
    let h_vocab = thread::spawn(move || build_vocab_cache(&python_c2, &tok_for_cache, &vocab_out));

    h_export
        .join()
        .map_err(|_| Error::Model("ONNX export thread panicked".into()))??;
    h_vocab
        .join()
        .map_err(|_| Error::Model("vocab cache thread panicked".into()))??;
    eprintln!(
        "[provision]   export + vocab cache ({:.1}s)",
        t_proc.elapsed().as_secs_f64()
    );

    // Apply AutoCast mixed precision for TRT 11 strongly-typed compilation
    autocast_mixed_precision(&python, &final_onnx)?;

    // Clean up raw ONNX
    let _ = std::fs::remove_file(&raw_onnx);

    eprintln!(
        "[provision] model '{}' ready ({:.1}s total)",
        model,
        t_start.elapsed().as_secs_f64()
    );
    Ok(model_dir)
}

/// Apply AutoCast mixed precision (FP16 Cast nodes around MatMul/Gemm) for TRT 11.
fn autocast_mixed_precision(python: &str, onnx_path: &Path) -> Result<(), Error> {
    eprintln!("[provision]   applying AutoCast mixed precision...");

    let script = include_str!("../scripts/autocast_fp16.py");
    let script_path = onnx_path.with_file_name(".autocast_fp16.py");
    std::fs::write(&script_path, script)?;

    let result = Command::new(python)
        .arg(&script_path)
        .arg("--input")
        .arg(onnx_path)
        .arg("--output")
        .arg(onnx_path)
        .output()
        .map_err(|e| Error::Model(format!("failed to run {} for AutoCast: {}", python, e)))?;

    let _ = std::fs::remove_file(&script_path);

    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        return Err(Error::Model(format!("AutoCast failed: {}", stderr.trim())));
    }

    let size = std::fs::metadata(onnx_path).map(|m| m.len()).unwrap_or(0);
    eprintln!("[provision]   AutoCast done ({:.1} MB)", size as f64 / 1e6);
    Ok(())
}

/// Install Python packages needed for provisioning.
fn ensure_python_deps(python: &str) -> Result<(), Error> {
    eprintln!("[provision]   ensuring python deps (onnx, numpy, tokenizers)...");

    let output = Command::new(python)
        .args([
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "onnx==1.16.1",
            "numpy==1.26.4",
            "tokenizers==0.20.3",
        ])
        .output()
        .map_err(|e| Error::Model(format!("failed to run pip ({}): {}", python, e)))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::Model(format!(
            "pip install failed: {}",
            stderr.trim()
        )));
    }

    Ok(())
}

/// Download a single file from HuggingFace Hub.
/// Uses temp file + atomic rename to prevent partial/corrupt cache entries.
fn download_hf_file(repo: &str, revision: &str, file_path: &str, dest: &Path) -> Result<(), Error> {
    if dest.exists() {
        let size = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
        if size > 0 {
            return Ok(());
        }
        let _ = std::fs::remove_file(dest);
    }
    let url = format!(
        "https://huggingface.co/{}/resolve/{}/{}",
        repo, revision, file_path
    );
    eprintln!("[provision]   downloading {}...", url);

    let tmp_dest = dest.with_extension("tmp");
    let output = Command::new("curl")
        .args([
            "-fSL",
            "--retry",
            "3",
            "-o",
            &tmp_dest.to_string_lossy(),
            &url,
        ])
        .output()
        .map_err(|e| Error::Model(format!("failed to run curl: {}", e)))?;

    if !output.status.success() {
        let _ = std::fs::remove_file(&tmp_dest);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::Model(format!(
            "download failed: {} — {}",
            url,
            stderr.trim()
        )));
    }

    let size = std::fs::metadata(&tmp_dest).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        let _ = std::fs::remove_file(&tmp_dest);
        return Err(Error::Model(format!(
            "download produced empty file: {}",
            url
        )));
    }

    std::fs::rename(&tmp_dest, dest)?;
    eprintln!(
        "[provision]   saved {} ({:.1} MB)",
        dest.display(),
        size as f64 / 1e6
    );
    Ok(())
}

/// Run the Python export script to append pooling + L2-norm to the ONNX model.
fn export_with_pooling(
    python: &str,
    raw_onnx: &Path,
    output: &Path,
    hidden_dim: usize,
    pooling: Pooling,
) -> Result<(), Error> {
    let pooling_str = match pooling {
        Pooling::Mean => "mean",
        Pooling::Cls => "cls",
        Pooling::LastToken => "last-token",
    };
    eprintln!(
        "[provision]   appending {}-pool + L2-norm to ONNX...",
        pooling_str
    );

    let script = include_str!("../scripts/export_pooling.py");

    let script_path = output.with_file_name(".export_pooling.py");
    std::fs::write(&script_path, script)?;

    let result = Command::new(python)
        .arg(&script_path)
        .arg("--input")
        .arg(raw_onnx)
        .arg("--output")
        .arg(output)
        .arg("--hidden-dim")
        .arg(hidden_dim.to_string())
        .arg("--pooling")
        .arg(pooling_str)
        .output()
        .map_err(|e| Error::Model(format!("failed to run {} for ONNX export: {}", python, e)))?;

    let _ = std::fs::remove_file(&script_path);

    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        return Err(Error::Model(format!(
            "ONNX export failed: {}",
            stderr.trim()
        )));
    }

    if !is_nonempty_file(output) {
        return Err(Error::Model(
            "ONNX export produced no non-empty output file".to_string(),
        ));
    }

    let size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "[provision]   model.onnx ready ({:.1} MB)",
        size as f64 / 1e6
    );
    Ok(())
}

/// Convert ONNX graph to full FP16 for TRT 11 strongly-typed compilation.
/// Run the Python script to build vocab_cache.bin from tokenizer.json.
fn build_vocab_cache(python: &str, tokenizer_path: &Path, output: &Path) -> Result<(), Error> {
    if output.exists() {
        if is_nonempty_file(output) {
            return Ok(());
        }
        let _ = std::fs::remove_file(output);
    }
    eprintln!("[provision]   building vocab cache...");

    let script = include_str!("../scripts/build_vocab_cache.py");
    let script_path = output.with_file_name(".build_vocab_cache.py");
    std::fs::write(&script_path, script)?;

    let result = Command::new(python)
        .arg(&script_path)
        .arg("--tokenizer")
        .arg(tokenizer_path)
        .arg("--output")
        .arg(output)
        .output()
        .map_err(|e| Error::Model(format!("failed to run {} for vocab cache: {}", python, e)))?;

    let _ = std::fs::remove_file(&script_path);

    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        return Err(Error::Model(format!(
            "vocab cache build failed: {}",
            stderr.trim()
        )));
    }

    if !is_nonempty_file(output) {
        return Err(Error::Model(
            "vocab cache build produced no non-empty output file".to_string(),
        ));
    }

    let size = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "[provision]   vocab_cache.bin ready ({:.1} MB)",
        size as f64 / 1e6
    );
    Ok(())
}

// ─── Local Engine Cache ─────────────────────────────────────────────────────

/// Build the local engine filename.
pub fn engine_filename(batch_size: usize, seq_len: usize) -> String {
    format!("model_b{}_s{}_mixed.engine", batch_size, seq_len)
}

const ENGINE_MANIFEST: &str = ".engine_manifest.json";

/// Check local engine manifest against current environment. If stale, delete all local engines.
pub fn invalidate_stale_engines(model_dir: &Path, gpu_arch: &str, trt_tag: &str, onnx_md5: &str) {
    let manifest_path = model_dir.join(ENGINE_MANIFEST);
    let current = format!(
        r#"{{"gpu_arch":"{}","trt_tag":"{}","onnx_md5":"{}"}}"#,
        gpu_arch, trt_tag, onnx_md5
    );

    if manifest_path.exists() {
        if let Ok(existing) = std::fs::read_to_string(&manifest_path) {
            if existing.trim() == current.trim() {
                return;
            }
        }
        eprintln!("[provision] engine manifest mismatch — purging stale local engines");
    }

    // Delete all local engine files
    if let Ok(entries) = std::fs::read_dir(model_dir) {
        for entry in entries.filter_map(|e| e.ok()) {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.ends_with("_mixed.engine") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    // Write fresh manifest
    let _ = std::fs::write(&manifest_path, &current);
}

/// Detect TRT version tag (e.g. "trt11.0_cu132").
/// Tries Python tensorrt import first, falls back to RPM query.
pub fn detect_trt_tag() -> Option<String> {
    let trt = detect_trt_version_string()?;

    // CUDA version: try nvcc, then extract from RPM package suffix
    let cuda = detect_cuda_version_string().unwrap_or_else(|| "cu0".to_string());

    Some(format!("{}_{}", trt, cuda))
}

fn detect_trt_version_string() -> Option<String> {
    // Try Python import
    if let Ok(output) = Command::new("python3")
        .args(["-c", "import tensorrt; print(tensorrt.__version__)"])
        .output()
    {
        if output.status.success() {
            let ver = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let parts: Vec<&str> = ver.split('.').collect();
            if parts.len() >= 2 {
                return Some(format!("trt{}.{}", parts[0], parts[1]));
            }
        }
    }

    // Fallback: RPM query (DLAMI installs TRT via system packages)
    if let Ok(output) = Command::new("rpm")
        .args(["-q", "--queryformat", "%{VERSION}", "libnvinfer11"])
        .output()
    {
        if output.status.success() {
            let ver = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let parts: Vec<&str> = ver.split('.').collect();
            if parts.len() >= 2 {
                return Some(format!("trt{}.{}", parts[0], parts[1]));
            }
        }
    }

    None
}

fn detect_cuda_version_string() -> Option<String> {
    // RPM first (deterministic — always available on DLAMI)
    if let Ok(output) = Command::new("rpm").args(["-q", "libnvinfer11"]).output() {
        if output.status.success() {
            let rpm_name = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if let Some(idx) = rpm_name.find("cuda") {
                let after = &rpm_name[idx + 4..];
                let ver: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '.')
                    .collect();
                let parts: Vec<&str> = ver.split('.').collect();
                if parts.len() >= 2 {
                    return Some(format!("cu{}{}", parts[0], parts[1]));
                }
            }
        }
    }

    // Fallback: nvcc
    if let Ok(output) = Command::new("nvcc").args(["--version"]).output() {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            for line in stdout.lines() {
                if line.contains("release") {
                    if let Some(after) = line.split("release ").nth(1) {
                        let ver = after.split(',').next()?.trim();
                        let parts: Vec<&str> = ver.split('.').collect();
                        if parts.len() >= 2 {
                            return Some(format!("cu{}{}", parts[0], parts[1]));
                        }
                    }
                }
            }
        }
    }

    None
}

/// Compute ONNX artifact MD5 (first 8 chars). Hashes model.onnx + any external data files.
pub fn onnx_md5(onnx_path: &Path) -> Option<String> {
    use std::io::Read;
    let mut hasher = md5_context();
    let dir = onnx_path.parent()?;
    let base = onnx_path.file_name()?.to_str()?;

    let mut paths = vec![onnx_path.to_path_buf()];
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut extras: Vec<PathBuf> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                let name = p.file_name().unwrap_or_default().to_str().unwrap_or("");
                name == format!("{}_data", base) || name.ends_with(".onnx_data")
            })
            .collect();
        extras.sort();
        paths.extend(extras);
    }

    for path in &paths {
        let name = path.file_name()?.to_str()?;
        let size = std::fs::metadata(path).ok()?.len();
        hasher.update(name.as_bytes());
        hasher.update(size.to_string().as_bytes());
        let mut file = std::fs::File::open(path).ok()?;
        let mut buf = [0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf).ok()?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
    }

    Some(hasher.finalize_hex()[..8].to_string())
}

struct Md5Context {
    state: [u32; 4],
    count: u64,
    buffer: [u8; 64],
    buf_len: usize,
}

fn md5_context() -> Md5Context {
    Md5Context {
        state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476],
        count: 0,
        buffer: [0; 64],
        buf_len: 0,
    }
}

impl Md5Context {
    fn update(&mut self, data: &[u8]) {
        self.count += data.len() as u64;
        let mut offset = 0;
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buffer[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buffer[self.buf_len..64].copy_from_slice(&data[..need]);
            self.transform();
            self.buf_len = 0;
            offset = need;
        }
        while offset + 64 <= data.len() {
            self.buffer.copy_from_slice(&data[offset..offset + 64]);
            self.transform();
            offset += 64;
        }
        if offset < data.len() {
            let rem = data.len() - offset;
            self.buffer[..rem].copy_from_slice(&data[offset..]);
            self.buf_len = rem;
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.count * 8;
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0]);
        }
        self.update(&bit_len.to_le_bytes());
        let mut out = String::with_capacity(32);
        for &s in &self.state {
            for b in s.to_le_bytes() {
                out.push_str(&format!("{:02x}", b));
            }
        }
        out
    }

    fn transform(&mut self) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([
                self.buffer[i * 4],
                self.buffer[i * 4 + 1],
                self.buffer[i * 4 + 2],
                self.buffer[i * 4 + 3],
            ]);
        }
        let (mut a, mut b, mut c, mut d) =
            (self.state[0], self.state[1], self.state[2], self.state[3]);

        const S: [[u32; 4]; 4] = [
            [7, 12, 17, 22],
            [5, 9, 14, 20],
            [4, 11, 16, 23],
            [6, 10, 15, 21],
        ];
        const K: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
            0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
            0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
            0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
            0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
            0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
            0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
            0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
            0xeb86d391,
        ];

        for i in 0..64u32 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let round = i / 16;
            let s_val = S[round as usize][(i % 4) as usize];
            b = b.wrapping_add(
                (a.wrapping_add(f)
                    .wrapping_add(K[i as usize])
                    .wrapping_add(m[g as usize]))
                .rotate_left(s_val),
            );
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}

/// Detect GPU architecture string (e.g. "sm_80" for A100).
pub fn detect_gpu_arch() -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=compute_cap",
            "--format=csv,noheader,nounits",
            "-i",
            "0",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let cap = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if cap.is_empty() {
        return None;
    }
    Some(format!("sm_{}", cap.replace('.', "")))
}
