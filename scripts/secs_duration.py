"""How does ECAPA2 speaker similarity (SECS) depend on clip length? Real speech, known speakers.

Protocol (fixed before any run): docs/evidence/secs_duration/PROTOCOL.md. The SHA-256 of the protocol and of this
script is written into the output, so a result is tied to the exact version that produced it.

Usage:
    python scripts/secs_duration.py --out_dir runs/secs_duration
"""

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

PROTOCOL = os.path.join(REPO_ROOT, "docs", "evidence", "secs_duration", "PROTOCOL.md")
REF_LOCK = os.path.join(REPO_ROOT, "eval", "dataset", "reference_voices.lock.json")
HELDOUT_PINS = os.path.join(REPO_ROOT, "docs", "evidence", "phase6_heldout", "source_pins.json")
URL = "http://festvox.org/cmu_arctic/packed/cmu_us_{s}_arctic.tar.bz2"

SPEAKERS: Dict[str, str] = {"slt": "female", "clb": "female", "bdl": "male", "awb": "male", "ksp": "male",
                            "rms": "male", "jmk": "male"}
DURATIONS: Tuple = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, "full")
TEST_RANGE = (100, 399)          # arctic_a0100 .. arctic_a0399, in order
TEST_PER_SPEAKER = 60
MIN_TEST_S = 3.0
ENROL_PREFIX = "arctic_b"
BOOTSTRAP = 2000
SEED = 0
SECS_MARGIN = 0.02               # the project's TTS SECS gate margin
AUC_MARGIN = 0.01


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expected_pins() -> Dict[str, str]:
    """Archive SHA-256 per speaker, from pins recorded before this study."""
    with open(REF_LOCK, encoding="utf-8") as f:
        lock = json.load(f)["voices"]
    pins = {v["source_url"].split("cmu_us_")[1].split("_arctic")[0]: v["tarball_sha256"] for v in lock.values()}
    with open(HELDOUT_PINS, encoding="utf-8") as f:
        held = json.load(f)
    for s in ("rms", "jmk"):
        pins[s] = held[URL.format(s=s)]
    missing = set(SPEAKERS) - set(pins)
    if missing:
        raise SystemExit(f"no pin for {sorted(missing)}")
    return {s: pins[s] for s in SPEAKERS}


def fetch(speaker: str, sha: str, cache_dir: str) -> str:
    from eval.reference_voices import download
    path = os.path.join(cache_dir, f"cmu_us_{speaker}_arctic.tar.bz2")
    if not os.path.exists(path):
        download(URL.format(s=speaker), path)
    got = sha256_file(path)
    if got != sha:
        raise SystemExit(f"{path}: SHA-256 {got} != pinned {sha}")
    return path


def read_wavs(tar_path: str, speaker: str) -> Dict[str, Tuple[np.ndarray, int]]:
    import soundfile as sf
    root = f"cmu_us_{speaker}_arctic/wav/"
    out = {}
    with tarfile.open(tar_path, "r:bz2") as tar:
        for m in tar:
            if m.isfile() and m.name.startswith(root) and m.name.endswith(".wav"):
                data, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32", always_2d=True)
                out[os.path.basename(m.name)[:-4]] = (data.mean(axis=1), sr)
    return out


def select_test(wavs: Dict[str, Tuple[np.ndarray, int]], trim) -> List[str]:
    """First TEST_PER_SPEAKER utterances in TEST_RANGE whose trimmed length is at least MIN_TEST_S."""
    chosen = []
    for i in range(TEST_RANGE[0], TEST_RANGE[1] + 1):
        name = f"arctic_a{i:04d}"
        if name in wavs:
            wav, sr = wavs[name]
            if len(trim(wav, sr)) >= MIN_TEST_S * sr:
                chosen.append(name)
        if len(chosen) == TEST_PER_SPEAKER:
            return chosen
    raise SystemExit(f"only {len(chosen)} test utterances of at least {MIN_TEST_S} s")


def crop(wav: np.ndarray, sr: int, duration) -> np.ndarray:
    return wav if duration == "full" else wav[: int(round(duration * sr))]


def auc(target: np.ndarray, nontarget: np.ndarray) -> float:
    """P(target score > non-target score), ties counted half (Mann-Whitney)."""
    non = np.sort(nontarget)
    below = np.searchsorted(non, target, side="left")
    ties = np.searchsorted(non, target, side="right") - below
    return float((below + 0.5 * ties).mean() / len(non))


def eer(target: np.ndarray, nontarget: np.ndarray) -> float:
    """Equal error rate: where false rejection of targets equals false acceptance of non-targets."""
    tgt, non = np.sort(target), np.sort(nontarget)
    thresholds = np.unique(np.concatenate([tgt, non]))
    frr = np.searchsorted(tgt, thresholds, side="left") / len(tgt)
    far = 1.0 - np.searchsorted(non, thresholds, side="left") / len(non)
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2)


def shortest_meeting(durations, upper_bounds: Dict, margin: float):
    """Shortest numeric duration whose interval upper bound is within margin; None if none."""
    ok = [d for d in durations if d != "full" and upper_bounds[d] <= margin]
    return min(ok) if ok else None


def analyse(trials: Dict, genders: Dict[str, str], boot: int = BOOTSTRAP, seed: int = SEED) -> Dict:
    """trials[d] = list of dicts {spk, utt, target: float, nontarget: {spk: float}} per test utterance."""
    rng = np.random.default_rng(seed)
    durations = list(trials)
    rows0 = trials[durations[0]]
    spk_of = [r["spk"] for r in rows0]
    others = [sorted(r["nontarget"]) for r in rows0]
    same = np.array([[genders[o] == genders[r["spk"]] for o in others[i]] for i, r in enumerate(rows0)])
    tgt = {d: np.array([r["target"] for r in trials[d]]) for d in durations}
    non = {d: np.array([[r["nontarget"][o] for o in others[i]] for i, r in enumerate(trials[d])]) for d in durations}
    by_spk: Dict[str, List[int]] = {}
    for i, s in enumerate(spk_of):
        by_spk.setdefault(s, []).append(i)
    boot_idx = [np.concatenate([rng.choice(v, size=len(v), replace=True) for v in by_spk.values()])
                for _ in range(boot)]
    full_idx = np.arange(len(rows0))

    def stats(idx, d, sg):
        t = tgt[d][idx]
        n = non[d][idx][same[idx]] if sg else non[d][idx].ravel()
        return t.mean(), auc(t, n), eer(t, n)

    out = {"durations": {}, "decisions": {}}
    for subset in ("all", "same_gender"):
        sg = subset == "same_gender"
        point = {d: stats(full_idx, d, sg) for d in durations}
        draws = {d: np.array([stats(b, d, sg) for b in boot_idx]) for d in durations}
        res, secs_up, auc_up = {}, {}, {}
        for d in durations:
            dsecs = draws["full"][:, 0] - draws[d][:, 0]
            dauc = draws["full"][:, 1] - draws[d][:, 1]
            secs_up[d], auc_up[d] = float(np.percentile(dsecs, 97.5)), float(np.percentile(dauc, 97.5))
            ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
            res[str(d)] = {
                "mean_target_secs": float(point[d][0]), "mean_target_secs_ci": ci(draws[d][:, 0]),
                "auc": float(point[d][1]), "auc_ci": ci(draws[d][:, 1]),
                "eer": float(point[d][2]), "eer_ci": ci(draws[d][:, 2]),
                "secs_drop_vs_full_ci": ci(dsecs), "auc_drop_vs_full_ci": ci(dauc),
            }
        out["durations"][subset] = res
        out["decisions"][subset] = {
            "shortest_duration_secs_within_margin": shortest_meeting(durations, secs_up, SECS_MARGIN),
            "shortest_duration_auc_within_margin": shortest_meeting(durations, auc_up, AUC_MARGIN),
            "secs_margin": SECS_MARGIN, "auc_margin": AUC_MARGIN,
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cache_dir", default=os.path.join(REPO_ROOT, "runs", "_cache", "cmu_arctic"))
    p.add_argument("--device", default=None)
    args = p.parse_args()

    out_path = os.path.join(args.out_dir, "secs_duration.json")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; never overwritten (record a rerun as a new attempt)")
    import torch
    from eval.metrics import SpeakerSimilarity
    from eval.reference_voices import assemble_clip, trim_edges

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pins = expected_pins()
    sim = SpeakerSimilarity(device=device)
    enrol_emb, tests, enrol_used = {}, {}, {}
    for spk in SPEAKERS:
        wavs = read_wavs(fetch(spk, pins[spk], args.cache_dir), spk)
        b_names = sorted(n for n in wavs if n.startswith(ENROL_PREFIX))
        srs = {wavs[n][1] for n in wavs}
        if len(srs) != 1:
            raise SystemExit(f"{spk}: mixed sample rates {srs}")
        sr = srs.pop()
        clip, used = assemble_clip([wavs[n][0] for n in b_names], sr)
        enrol_used[spk] = [b_names[i] for i in used]
        enrol_emb[spk] = sim.embed(clip, sr)
        names = select_test(wavs, trim_edges)
        tests[spk] = [(n, trim_edges(wavs[n][0], sr), sr) for n in names]

    trials = {d: [] for d in DURATIONS}
    for spk, items in tests.items():
        for name, wav, sr in items:
            for d in DURATIONS:
                e = sim.embed(crop(wav, sr, d), sr)
                scores = {o: float(torch.cosine_similarity(e.flatten(), enrol_emb[o].flatten(), dim=0))
                          for o in SPEAKERS}
                trials[d].append({"spk": spk, "utt": name, "target": scores.pop(spk), "nontarget": scores})

    result = analyse(trials, SPEAKERS)
    result["inputs"] = {
        "protocol_sha256": sha256_file(PROTOCOL), "script_sha256": sha256_file(os.path.abspath(__file__)),
        "archive_sha256": pins, "speakers": SPEAKERS, "enrolment_utterances": enrol_used,
        "test_utterances": {s: [n for n, _, _ in v] for s, v in tests.items()},
        "durations": [str(d) for d in DURATIONS], "bootstrap": BOOTSTRAP, "seed": SEED, "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__,
    }
    result["trials"] = {str(d): v for d, v in trials.items()}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result["decisions"], indent=1))


if __name__ == "__main__":
    main()
