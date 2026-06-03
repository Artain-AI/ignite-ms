# ═══════════════════════════════════════════════════════════════════════
# Stage 1: Build the Rust binary
# ═══════════════════════════════════════════════════════════════════════
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04 AS builder

# TRT 11 dev packages (the CUDA base image already has the NVIDIA apt repo)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gcc g++ pkg-config \
        libnvinfer11 libnvinfer-dev libnvinfer-headers-dev \
        libnvonnxparsers11 libnvonnxparsers-dev && \
    rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.85.0
ENV PATH="/root/.cargo/bin:${PATH}"

ENV CUDA_INCLUDE_PATH=/usr/local/cuda/include
ENV CUDA_LIB_PATH=/usr/local/cuda/lib64
ENV TRT_INCLUDE_PATH=/usr/include/x86_64-linux-gnu
ENV TRT_LIB_PATH=/usr/lib/x86_64-linux-gnu

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY native/ native/

RUN cargo build --release -p ignite-ms-embed -p ignite-ms-bench

# ═══════════════════════════════════════════════════════════════════════
# Stage 2: Runtime image
# ═══════════════════════════════════════════════════════════════════════
FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04

LABEL org.opencontainers.image.source="https://github.com/Artain-AI/ignite-ms"
LABEL org.opencontainers.image.version="v1.1.0"
LABEL ai.artain.ignite-ms.tensorrt="11.0.0"
LABEL ai.artain.ignite-ms.cuda="12.6"

# TRT 11 runtime libs (NVIDIA apt repo already present in CUDA base image)
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl python3 python3-pip \
        libnvinfer11 libnvonnxparsers11 && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir onnx==1.16.1 numpy==1.26.4 tokenizers==0.20.3

COPY --from=builder /build/target/release/ignite-ms /usr/local/bin/ignite-ms
COPY --from=builder /build/target/release/ignite-ms-bench /usr/local/bin/ignite-ms-bench
COPY crates/ignite-ms/scripts/ /opt/ignite-ms/scripts/

ENV IGNITE_MS_CACHE=/opt/ignite-ms/cache
RUN mkdir -p /opt/ignite-ms/cache

ENTRYPOINT ["ignite-ms"]
CMD ["--help"]
