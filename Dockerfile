# Compact, Turnkey NVIDIA A100 (CUDA 12.4) Training Container for OlfFormer-407
# Base already includes PyTorch 2.5.1 + CUDA 12.4 + cuDNN 9 + Python 3.11 (~3.4 GB compressed)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

LABEL org.opencontainers.image.title="OlfFormer-407 A100 Foundation Trainer"
LABEL org.opencontainers.image.description="66-hour A100 training pipeline: Mol3D-OdorEncoder + ESM-2 650M/3B LoRA + Two-State 3D Pocket Cross-Attention + Differentiable 407-OR Boltzmann ODT Thermostat"
LABEL org.opencontainers.image.source="https://github.com/alexanderh2seo4/olfformer-407-a100"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/cache/hf \
    OLF_DATA_DIR=/workspace/data_bundle \
    OLF_OUT_DIR=/workspace/outputs \
    OLF_CACHE_DIR=/workspace/cache \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512

# Minimal headless system libs required by RDKit & Matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
        libxrender1 libxext6 libexpat1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install pinned, compact Python stack (zero conda bloat)
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r /workspace/requirements.txt

# Copy compact self-contained data bundle (~13.5 MB) + training code
COPY data_bundle /workspace/data_bundle
COPY src /workspace/src
COPY run_a100_60h.sh /workspace/run_a100_60h.sh
RUN chmod +x /workspace/run_a100_60h.sh && mkdir -p /workspace/outputs /workspace/cache

VOLUME ["/workspace/outputs", "/workspace/cache"]

ENTRYPOINT ["/workspace/run_a100_60h.sh"]
CMD ["--mode", "a100_66h", "--hours", "66"]
