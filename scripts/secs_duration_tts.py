"""Follow-up to scripts/secs_duration.py: the same SECS-vs-clip-length measurement on stock XTTS-v2 output.

Protocol (fixed before any run): docs/evidence/secs_duration/PROTOCOL_synthetic.md. Crops, trials and analysis are
imported from scripts/secs_duration.py unchanged.

Usage (after scripts/fetch_reference_voices.py):
    python scripts/secs_duration_tts.py --out_dir runs/secs_duration_tts
"""

import argparse
import json
import os
import sys
from typing import Dict

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.secs_duration import DURATIONS, MIN_TEST_S, analyse, crop, sha256_file  # noqa: E402

PROTOCOL = os.path.join(REPO_ROOT, "docs", "evidence", "secs_duration", "PROTOCOL_synthetic.md")
ARTIFACT_LOCK = os.path.join(REPO_ROOT, "artifacts.lock.json")
CHECKPOINT_FILES = ("model.pth", "config.json", "vocab.json")
VOICES: Dict[str, str] = {"arctic_slt": "female", "arctic_clb": "female", "arctic_bdl": "male",
                          "arctic_awb": "male", "arctic_ksp": "male"}
SENTENCE_IDS = tuple(f"en_{i}" for i in range(31, 41))
SEEDS = (42, 123, 999)
TEMPERATURE = 0.75


def check_checkpoint(checkpoint_dir: str) -> Dict[str, str]:
    with open(ARTIFACT_LOCK, encoding="utf-8") as f:
        lock = json.load(f)
    got = {}
    for name in CHECKPOINT_FILES:
        sha = sha256_file(os.path.join(checkpoint_dir, name))
        if sha != lock[name]["sha256"]:
            raise SystemExit(f"{checkpoint_dir}/{name}: SHA-256 {sha} != locked {lock[name]['sha256']}")
        got[name] = sha
    return got


def sentences() -> Dict[str, str]:
    from eval.dataset import DEFAULT_EVAL_SET_PATH, load_eval_set
    english = {s["id"]: s for s in load_eval_set(DEFAULT_EVAL_SET_PATH)["english_sentences"]}
    chosen = {i: english[i]["text"] for i in SENTENCE_IDS}
    if any(english[i]["category"] != "long_complex" for i in SENTENCE_IDS):
        raise SystemExit("protocol expects the long_complex sentences en_31-en_40")
    return chosen


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--checkpoint_dir", default=os.path.join(REPO_ROOT, "xtts_base"))
    args = p.parse_args()

    out_path = os.path.join(args.out_dir, "secs_duration_tts.json")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; never overwritten (record a rerun as a new attempt)")
    import torch
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    from eval.metrics import SpeakerSimilarity
    from eval.reference_voices import DEFAULT_LOCK_PATH, DEFAULT_OUT_DIR, trim_edges, verify_reference_voices
    from xtts_trainer import patch_xtts_prevent_checkpoint_mutation
    from xtts_trainer.spec import SPEC

    ckpt_sha = check_checkpoint(args.checkpoint_dir)
    ref_paths = verify_reference_voices(DEFAULT_OUT_DIR, DEFAULT_LOCK_PATH)
    with open(DEFAULT_LOCK_PATH, encoding="utf-8") as f:
        ref_sha = {v: e["clip_sha256"] for v, e in json.load(f)["voices"].items()}
    missing = set(VOICES) - set(ref_paths)
    if missing:
        raise SystemExit(f"reference voices missing from the lock: {sorted(missing)}")
    texts = sentences()

    patch_xtts_prevent_checkpoint_mutation()
    config = XttsConfig()
    config.load_json(os.path.join(args.checkpoint_dir, "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_path=os.path.join(args.checkpoint_dir, "model.pth"),
                          vocab_path=os.path.join(args.checkpoint_dir, "vocab.json"), use_deepspeed=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    sr = SPEC.output_sample_rate
    sim = SpeakerSimilarity(device=device)

    import soundfile as sf
    ref_emb, cond = {}, {}
    for v in VOICES:
        path = ref_paths[v]
        wav, wav_sr = sf.read(path, dtype="float32", always_2d=True)
        ref_emb[v] = sim.embed(wav.mean(axis=1), wav_sr)
        cond[v] = model.get_conditioning_latents(audio_path=[path])

    trials = {d: [] for d in DURATIONS}
    excluded, lengths = [], []
    for v in VOICES:
        lat, spk = cond[v]
        for sid, text in texts.items():
            for seed in SEEDS:
                torch.manual_seed(seed)
                np.random.seed(seed)
                with torch.inference_mode():
                    out = model.inference(text=text, language="en", gpt_cond_latent=lat, speaker_embedding=spk,
                                          temperature=TEMPERATURE)
                wav = trim_edges(np.asarray(out["wav"], dtype=np.float32).squeeze(), sr)
                if len(wav) < MIN_TEST_S * sr:
                    excluded.append({"voice": v, "id": sid, "seed": seed, "trimmed_s": len(wav) / sr})
                    continue
                lengths.append(len(wav) / sr)
                for d in DURATIONS:
                    e = sim.embed(crop(wav, sr, d), sr)
                    scores = {o: float(torch.cosine_similarity(e.flatten(), ref_emb[o].flatten(), dim=0))
                              for o in VOICES}
                    trials[d].append({"spk": v, "utt": f"{sid}_s{seed}", "target": scores.pop(v),
                                      "nontarget": scores})

    result = analyse(trials, VOICES)
    result["inputs"] = {
        "protocol_sha256": sha256_file(PROTOCOL), "script_sha256": sha256_file(os.path.abspath(__file__)),
        "checkpoint_sha256": ckpt_sha, "reference_voice_sha256": {v: ref_sha[v] for v in VOICES},
        "voices": VOICES, "sentences": list(texts), "seeds": list(SEEDS), "temperature": TEMPERATURE,
        "takes_used": len(lengths), "takes_excluded": excluded,
        "take_length_s": {"min": min(lengths), "median": float(np.median(lengths)), "max": max(lengths)},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__,
    }
    result["trials"] = {str(d): v for d, v in trials.items()}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({"decisions": result["decisions"], "takes_used": len(lengths),
                      "takes_excluded": len(excluded)}, indent=1))


if __name__ == "__main__":
    main()
