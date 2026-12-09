"""
Prebuilt Runpod Serverless Music L0 Eval Worker (v2 Docker Image: audio decoded once per song)
All dependencies, repos (/opt/l0-repos), and HF checkpoints (/opt/hf) are baked
into the image. Loads all 3 models into CUDA VRAM on startup in ~6-10 seconds.

Models:
  1. MuQ-Eval-A1 (Musical Impression 1-5 -> mapped 0-100)
  2. Meta Audiobox Aesthetics (CE, CU, PC, PQ 1-10)
  3. Music2Emotion (Valence 1-9, Arousal 1-9, Predicted Moods)

Supports BOTH single-song requests (`audio_b64` / `audio_url`) and batch requests
(`items: [{song_id, filename, audio_b64|audio_url}, ...]`).
"""
from __future__ import annotations

import base64
import gc
import importlib.resources as _imp_res
import os
import sys
import tempfile
import time
import types
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import runpod
import soundfile as sf
import torch

MUQ_DIR = "/opt/l0-repos/MuQ-Eval"
M2E_DIR = "/opt/l0-repos/Music2Emotion"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE = os.environ.get("IMAGE_TAG", "ghcr.io/mazievu/video-mv-music-l0-eval:v2")

BOOT_ERRORS: dict[str, str] = {}
MUQ_MODEL = None
ABX_PRED = None
M2E_MODEL = None

t_boot = time.time()

# 1. Load MuQ-Eval-A1
try:
    if MUQ_DIR not in sys.path:
        sys.path.insert(0, MUQ_DIR)
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from src.model import MusicQualityModel

    cfg_path = hf_hub_download("zhudi2825/MuQ-Eval-A1", "config.yaml")
    ckpt_path = hf_hub_download("zhudi2825/MuQ-Eval-A1", "model_state_dict.pt")
    base_cfg = OmegaConf.load(f"{MUQ_DIR}/configs/base.yaml")
    exp_cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.merge(base_cfg, exp_cfg)
    MUQ_MODEL = MusicQualityModel(cfg)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    MUQ_MODEL.load_state_dict(state, strict=False)
    MUQ_MODEL.to(DEVICE).eval()
    print(f"[BOOT] MuQ-Eval-A1 ready ({time.time() - t_boot:.2f}s)", flush=True)
except Exception as exc:
    BOOT_ERRORS["muq_eval"] = f"{type(exc).__name__}: {exc}"
    print(f"[BOOT ERR] muq_eval: {BOOT_ERRORS['muq_eval']}", flush=True)

# 2. Load Meta Audiobox Aesthetics
try:
    t_abx = time.time()
    from audiobox_aesthetics.infer import initialize_predictor

    ABX_PRED = initialize_predictor()
    print(f"[BOOT] Audiobox Aesthetics ready ({time.time() - t_abx:.2f}s)", flush=True)
except Exception as exc:
    BOOT_ERRORS["audiobox_aesthetics"] = f"{type(exc).__name__}: {exc}"
    print(f"[BOOT ERR] audiobox_aesthetics: {BOOT_ERRORS['audiobox_aesthetics']}", flush=True)

# 3. Load Music2Emotion
try:
    t_m2e = time.time()
    sys.modules.setdefault("importlib_resources", _imp_res)
    sys.modules.setdefault("gradio", types.ModuleType("gradio"))
    orig_cwd = os.getcwd()
    os.chdir(M2E_DIR)
    if M2E_DIR not in sys.path:
        sys.path.insert(0, M2E_DIR)
    from music2emo import Music2emo

    M2E_MODEL = Music2emo()
    os.chdir(orig_cwd)
    print(f"[BOOT] Music2Emotion ready ({time.time() - t_m2e:.2f}s)", flush=True)
except Exception as exc:
    BOOT_ERRORS["music2emo"] = f"{type(exc).__name__}: {exc}"
    print(f"[BOOT ERR] music2emo: {BOOT_ERRORS['music2emo']}", flush=True)

LOAD_S = round(time.time() - t_boot, 2)
print(
    f"L0_PREBUILT_READY device={DEVICE} load_s={LOAD_S} boot_errors={BOOT_ERRORS}",
    flush=True,
)


def eval_muq(y: np.ndarray) -> dict:
    """`y` = the 24 kHz mono decode already made in score_single_item (was decoded twice before v2)."""
    t0 = time.time()
    target_sr = 24000
    win_samples = target_sr * 10
    dur = len(y) / target_sr
    fracs = [0.10, 0.26, 0.42, 0.58, 0.74, 0.90] if dur > 15.0 else [0.5]
    seg_scores = []
    with torch.no_grad():
        for f in fracs:
            start = max(0, min(max(0, len(y) - win_samples), int(len(y) * f - win_samples // 2)))
            seg = y[start : start + win_samples]
            if len(seg) < win_samples:
                seg = np.pad(seg, (0, win_samples - len(seg)))
            wav = torch.from_numpy(seg).float().unsqueeze(0).to(DEVICE)
            out = MUQ_MODEL(wav)
            mi = float(out["MI"].squeeze().cpu().item())
            seg_scores.append({"frac": f, "t_sec": round(start / target_sr, 1), "MI_1to5": round(mi, 3)})
    mean_mi = float(np.mean([s["MI_1to5"] for s in seg_scores]))
    rubric_0to4 = round(max(0.0, min(4.0, mean_mi - 1.0)), 2)
    return {
        "duration_s": round(dur, 2),
        "MI_mean_1to5": round(mean_mi, 3),
        "MI_min_1to5": round(min(s["MI_1to5"] for s in seg_scores), 3),
        "MI_max_1to5": round(max(s["MI_1to5"] for s in seg_scores), 3),
        "mapped_0to4": rubric_0to4,
        "mapped_0to100": round(rubric_0to4 * 25.0, 2),
        "segments": seg_scores,
        "latency_s": round(time.time() - t0, 2),
    }


def eval_audiobox(audio_path: str, tmp_dir: Path) -> dict:
    t0 = time.time()
    y, sr = librosa.load(audio_path, sr=44100, mono=False)
    n = y.shape[-1]
    win = sr * 20
    dur = n / sr
    fracs = [("intro", 0.08), ("mid", 0.42), ("climax", 0.72), ("outro", 0.90)] if dur > 25.0 else [("full", 0.0)]
    batch_inputs = []
    seg_meta = []
    for label, f in fracs:
        start = max(0, min(max(0, n - win), int(n * f)))
        seg = y[..., start : start + win]
        wav_path = tmp_dir / f"abx_{label}.wav"
        sf.write(str(wav_path), seg.T if seg.ndim == 2 else seg, sr)
        batch_inputs.append({"path": str(wav_path)})
        seg_meta.append({"label": label, "t_sec": round(start / sr, 1)})
    preds = ABX_PRED.forward(batch_inputs)
    seg_out = [{**m, **{k: round(float(v), 3) for k, v in p.items()}} for m, p in zip(seg_meta, preds)]
    means = {k: round(float(np.mean([s[k] for s in seg_out])), 3) for k in ("CE", "CU", "PC", "PQ")}
    return {"mean_1to10": means, "segments": seg_out, "latency_s": round(time.time() - t0, 2)}


def eval_music2emo(wav_path: str) -> dict:
    t0 = time.time()
    orig = os.getcwd()
    try:
        os.chdir(M2E_DIR)
        out = M2E_MODEL.predict(wav_path)
        return {
            "valence_1to9": round(float(out["valence"]), 3),
            "arousal_1to9": round(float(out["arousal"]), 3),
            "predicted_moods": list(out.get("predicted_moods") or []),
            "latency_s": round(time.time() - t0, 2),
        }
    finally:
        os.chdir(orig)


def score_single_item(inp: dict) -> dict:
    audio_b64 = inp.get("audio_b64") or inp.get("audio_base64")
    audio_url = inp.get("audio_url")
    if not audio_b64 and not audio_url:
        return {"error": "Provide audio_b64 or audio_url"}
    filename = inp.get("filename") or "song.wav"
    song_id = inp.get("song_id") or Path(filename).stem
    suffix = os.path.splitext(filename)[1] or ".wav"
    t_req = time.time()
    with tempfile.TemporaryDirectory(prefix="l0_") as td:
        tmp_dir = Path(td)
        raw_path = tmp_dir / f"input{suffix}"
        if audio_b64:
            if "," in audio_b64 and audio_b64.startswith("data:"):
                audio_b64 = audio_b64.split(",", 1)[1]
            raw_path.write_bytes(base64.b64decode(audio_b64))
        else:
            raw_path.write_bytes(urllib.request.urlopen(audio_url, timeout=60).read())
        y_pcm, sr_pcm = librosa.load(str(raw_path), sr=24000, mono=True)
        pcm_wav = tmp_dir / "input_24k.wav"
        sf.write(str(pcm_wav), y_pcm, sr_pcm)

        errors = dict(BOOT_ERRORS)
        muq_res = abx_res = m2e_res = None
        if MUQ_MODEL is not None:
            try:
                muq_res = eval_muq(y_pcm)
            except Exception as exc:
                errors["muq_eval"] = f"{type(exc).__name__}: {exc}"
        if ABX_PRED is not None:
            try:
                abx_res = eval_audiobox(str(raw_path), tmp_dir)
            except Exception as exc:
                errors["audiobox_aesthetics"] = f"{type(exc).__name__}: {exc}"
        if M2E_MODEL is not None:
            try:
                m2e_res = eval_music2emo(str(pcm_wav))
            except Exception as exc:
                errors["music2emo"] = f"{type(exc).__name__}: {exc}"

        parts = []
        if muq_res:
            parts.append(muq_res["mapped_0to100"])
        if abx_res:
            m = abx_res["mean_1to10"]
            parts.append(round(((m["CE"] + m["PQ"]) / 2.0) * 10.0, 2))
        composite = round(float(np.mean(parts)), 2) if parts else None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "song_id": song_id,
            "stage": "L0_SERVERLESS_BLIND",
            "image": IMAGE,
            "device": DEVICE,
            "load_s": LOAD_S,
            "total_s": round(time.time() - t_req, 2),
            "muq_eval": muq_res,
            "audiobox_aesthetics": abx_res,
            "music2emo": m2e_res,
            "L0_quality_composite_100": composite,
            "errors": errors,
        }


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    if inp.get("diag"):
        return {
            "image": IMAGE,
            "device": DEVICE,
            "load_s": LOAD_S,
            "ready": {
                "muq": MUQ_MODEL is not None,
                "audiobox": ABX_PRED is not None,
                "music2emo": M2E_MODEL is not None,
            },
            "boot_errors": BOOT_ERRORS,
        }
    items = inp.get("items")
    if isinstance(items, list) and items:
        t0 = time.time()
        results = [score_single_item(item) for item in items]
        return {
            "stage": "L0_SERVERLESS_BATCH",
            "image": IMAGE,
            "device": DEVICE,
            "load_s": LOAD_S,
            "count": len(results),
            "total_s": round(time.time() - t0, 2),
            "results": results,
        }
    return score_single_item(inp)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
