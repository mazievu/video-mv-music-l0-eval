FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

LABEL org.opencontainers.image.source="https://github.com/mazievu/video-mv-music-l0-eval"
LABEL org.opencontainers.image.description="Prebuilt Runpod Serverless worker for Music L0 Eval (MuQ-Eval-A1 + Meta Audiobox Aesthetics + Music2Emo)"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/opt/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends ffmpeg libsndfile1 git && \
    rm -rf /var/lib/apt/lists/*

# Ensure torchaudio matches container torch==2.8.0+cu128 without downgrading CUDA torch
RUN python -c "import torchaudio" 2>/dev/null || \
    python -m pip install --disable-pip-version-check --no-cache-dir --no-deps \
      torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# Core verified dependencies for MuQ-Eval-A1, Audiobox Aesthetics, and Music2Emotion
RUN python -m pip install --disable-pip-version-check --no-cache-dir \
    runpod \
    transformers==4.46.3 \
    "huggingface_hub>=0.28,<1.0" \
    hf_transfer \
    librosa \
    soundfile \
    "einops>=0.8.1" \
    omegaconf \
    hydra-core \
    peft \
    nnAudio \
    scipy \
    scikit-learn \
    encodec \
    beartype \
    ftfy \
    regex \
    torch-einops-utils \
    mido \
    chardet \
    joblib \
    jsonpickle \
    more-itertools \
    webcolors \
    pytorch-lightning

# Install packages that pin older torch with --no-deps so CUDA torch 2.8.0 stays intact
RUN python -m pip install --disable-pip-version-check --no-cache-dir --no-deps \
    easydict \
    x-clip \
    muq==0.1.0 \
    audiobox-aesthetics \
    mir_eval \
    pretty_midi \
    music21

# Clone model code repos at build time
RUN mkdir -p /opt/l0-repos /opt/hf && \
    git clone --depth 1 https://github.com/dgtql/MuQ-Eval.git /opt/l0-repos/MuQ-Eval && \
    git clone --depth 1 https://github.com/AMAAI-Lab/Music2Emotion.git /opt/l0-repos/Music2Emotion

COPY preload_models.py /opt/preload_models.py
COPY music_l0_worker.py /opt/music_l0_worker.py

# Fail-fast verification: download & instantiate ALL 3 models during image build
RUN python -u /opt/preload_models.py && rm -f /opt/preload_models.py

WORKDIR /opt
CMD ["python", "-u", "/opt/music_l0_worker.py"]
