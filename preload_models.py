"""
Build-time preloader & fail-fast verification for ALL 3 Music L0 Eval models:
  1. MuQ-Eval-A1 (OpenMuQ/MuQ-large-msd-iter + zhudi2825/MuQ-Eval-A1)
  2. Meta Audiobox Aesthetics (facebook/audiobox-aesthetics + WavLM backbone)
  3. Music2Emotion (AMAAI-Lab/Music2Emotion + m-a-p/MERT-v1-95M)

Runs on CPU during `docker build` so all HF checkpoints and Python modules are
baked into /opt/hf and any missing dependency fails the image build immediately.
"""
from __future__ import annotations

import importlib.resources as _imp_res
import os
import sys
import time
import types

import torch

os.environ.setdefault("HF_HOME", "/opt/hf")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

M2E_DIR = "/opt/l0-repos/Music2Emotion"
MUQ_DIR = "/opt/l0-repos/MuQ-Eval"

t0 = time.time()

# 1. Preload MuQ-Eval-A1
print("[PRELOAD 1/3] Loading MuQ-Eval-A1...", flush=True)
sys.path.insert(0, MUQ_DIR)
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from src.model import MusicQualityModel

cfg_path = hf_hub_download("zhudi2825/MuQ-Eval-A1", "config.yaml")
ckpt_path = hf_hub_download("zhudi2825/MuQ-Eval-A1", "model_state_dict.pt")
base_cfg = OmegaConf.load(f"{MUQ_DIR}/configs/base.yaml")
exp_cfg = OmegaConf.load(cfg_path)
cfg = OmegaConf.merge(base_cfg, exp_cfg)
muq_model = MusicQualityModel(cfg)
state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
muq_model.load_state_dict(state, strict=False)
del muq_model, state
print(f"[PRELOAD 1/3] MuQ-Eval-A1 OK ({time.time() - t0:.1f}s)", flush=True)

# 2. Preload Meta Audiobox Aesthetics
t1 = time.time()
print("[PRELOAD 2/3] Loading Meta Audiobox Aesthetics...", flush=True)
from audiobox_aesthetics.infer import initialize_predictor

abx_pred = initialize_predictor()
del abx_pred
print(f"[PRELOAD 2/3] Audiobox Aesthetics OK ({time.time() - t1:.1f}s)", flush=True)

# 3. Preload Music2Emotion (stub unused gradio + Python 3.12 importlib_resources alias)
t2 = time.time()
print("[PRELOAD 3/3] Loading Music2Emotion...", flush=True)
sys.modules.setdefault("importlib_resources", _imp_res)
sys.modules.setdefault("gradio", types.ModuleType("gradio"))
orig_cwd = os.getcwd()
os.chdir(M2E_DIR)
if M2E_DIR not in sys.path:
    sys.path.insert(0, M2E_DIR)
from music2emo import Music2emo

m2e_model = Music2emo()
del m2e_model
os.chdir(orig_cwd)
print(f"[PRELOAD 3/3] Music2Emotion OK ({time.time() - t2:.1f}s)", flush=True)

print(f"[PRELOAD DONE] All 3 L0 models baked & verified in {time.time() - t0:.1f}s!", flush=True)
