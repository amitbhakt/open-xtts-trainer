"""SECS-vs-duration study (docs/evidence/secs_duration/PROTOCOL.md): locked inputs and analysis maths."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import secs_duration as sd  # noqa: E402

EXPECTED_SPEAKER_PINS = {
    "slt": "7c173297916acf3cc7fcab2713be4c60b27312316765a90934651d367226b4ea",
    "clb": "3f16dc3f3b97955ea22623efb33b444341013fc660677b2e170efdcc959fa7c6",
    "bdl": "26b91aaf48b2799b2956792b4632c2f926cd0542f402b5452d5adecb60942904",
    "awb": "d74a950c9739a65f7bfc4dfa6187f2730fa03de5b8eb3f2da97a51b74df64d3c",
    "ksp": "8029cafce8296f9bed3022c44ef1e7953332b6bf6943c14b929f468122532717",
    "rms": "c6dc11235629c58441c071a7ba8a2d067903dfefbaabc4056d87da35b72ecda4",
    "jmk": "3a37c0e1dfc91e734fdbc88b562d9e2ebca621772402cdc693bbc9b09b211d73",
}


def _brute_auc(t, n):
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in t for b in n]))


def _brute_eer(t, n):
    best = None
    for th in np.unique(np.concatenate([t, n])):
        frr, far = (t < th).mean(), (n >= th).mean()
        if best is None or abs(frr - far) < best[0]:
            best = (abs(frr - far), (frr + far) / 2)
    return float(best[1])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_auc_and_eer_match_brute_force_including_ties(seed):
    rng = np.random.default_rng(seed)
    t = np.round(rng.normal(0.6, 0.1, 40), 2)
    n = np.round(rng.normal(0.3, 0.15, 90), 2)  # rounding forces ties
    assert sd.auc(t, n) == pytest.approx(_brute_auc(t, n))
    assert sd.eer(t, n) == pytest.approx(_brute_eer(t, n))


def test_perfect_and_chance_separation():
    assert sd.auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 1.0
    assert sd.eer(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == 0.0
    same = np.full(10, 0.5)
    assert sd.auc(same, same) == 0.5


def test_shortest_meeting_ignores_full_and_returns_none_when_nothing_qualifies():
    ups = {0.5: 0.05, 1.0: 0.015, 2.0: 0.001, "full": 0.0}
    assert sd.shortest_meeting(list(ups), ups, 0.02) == 1.0
    assert sd.shortest_meeting(list(ups), {**ups, 1.0: 0.03, 2.0: 0.03}, 0.02) is None


def _trials(rng, durations, drift):
    """Synthetic trials: target SECS rises with duration by `drift`, non-targets flat."""
    trials = {d: [] for d in durations}
    for spk in sd.SPEAKERS:
        for u in range(20):
            base = rng.normal(0.65, 0.05)
            nons = {o: float(rng.normal(0.2, 0.08)) for o in sd.SPEAKERS if o != spk}
            for d in durations:
                length = 4.0 if d == "full" else d
                trials[d].append({"spk": spk, "utt": f"u{u}", "target": float(base - drift / length),
                                  "nontarget": dict(nons)})
    return trials


def test_analysis_finds_the_duration_where_drift_falls_within_the_margin():
    durations = list(sd.DURATIONS)
    out = sd.analyse(_trials(np.random.default_rng(0), durations, drift=0.02), sd.SPEAKERS, boot=200)
    # drop vs full = 0.02/d - 0.005: 0.035 at 0.5 s, 0.015 at 1.0 s, so 1.0 s is the shortest within 0.02
    assert out["decisions"]["all"]["shortest_duration_secs_within_margin"] == 1.0
    assert out["durations"]["all"]["0.5"]["mean_target_secs"] < out["durations"]["all"]["full"]["mean_target_secs"]
    assert set(out["durations"]) == {"all", "same_gender"}


def test_same_gender_subset_only_uses_same_gender_impostors():
    trials = _trials(np.random.default_rng(1), list(sd.DURATIONS), drift=0.0)
    for rows in trials.values():
        for r in rows:  # cross-gender impostors trivially low, same-gender impostors overlapping the targets
            for o in r["nontarget"]:
                same = sd.SPEAKERS[o] == sd.SPEAKERS[r["spk"]]
                r["nontarget"][o] = 0.7 if same else -1.0
    out = sd.analyse(trials, sd.SPEAKERS, boot=50)
    assert out["durations"]["same_gender"]["full"]["eer"] > out["durations"]["all"]["full"]["eer"]


def test_crop_and_test_selection():
    sr = 16000
    wav = np.ones(5 * sr, dtype=np.float32)
    assert len(sd.crop(wav, sr, 0.75)) == 12000 and len(sd.crop(wav, sr, "full")) == len(wav)
    wavs = {f"arctic_a{i:04d}": (np.ones((2 if i % 2 else 4) * sr, dtype=np.float32), sr) for i in range(100, 400)}
    chosen = sd.select_test(wavs, lambda w, r: w)
    assert len(chosen) == sd.TEST_PER_SPEAKER and all(int(c[-4:]) % 2 == 0 for c in chosen)
    assert chosen[0] == "arctic_a0100"


def test_every_speaker_uses_a_pin_recorded_before_the_study():
    assert sd.expected_pins() == EXPECTED_SPEAKER_PINS
    assert sd.SPEAKERS["slt"] == "female" and sd.SPEAKERS["clb"] == "female"


def test_refuses_to_overwrite(tmp_path, monkeypatch):
    (tmp_path / "secs_duration.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["secs_duration.py", "--out_dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="never overwritten"):
        sd.main()


# --- synthetic-speech follow-up (PROTOCOL_synthetic.md) ---------------------------------------------------------
from scripts import secs_duration_tts as sdt  # noqa: E402


def test_follow_up_uses_the_long_sentences_and_the_eval_voices():
    texts = sdt.sentences()
    assert list(texts) == [f"en_{i}" for i in range(31, 41)]
    assert all(len(t) > 100 for t in texts.values())
    assert set(sdt.VOICES) == {"arctic_slt", "arctic_clb", "arctic_bdl", "arctic_awb", "arctic_ksp"}
    assert sdt.DURATIONS == sd.DURATIONS and sdt.analyse is sd.analyse  # same crops and analysis


def test_follow_up_refuses_a_checkpoint_that_differs_from_the_lock(tmp_path):
    for name in sdt.CHECKPOINT_FILES:
        (tmp_path / name).write_bytes(b"not the released file")
    with pytest.raises(SystemExit, match="SHA-256"):
        sdt.check_checkpoint(str(tmp_path))


# --- committed evidence integrity and reproduction (docs/evidence/secs_duration) ---------------------------------
EVIDENCE = ROOT / "docs" / "evidence" / "secs_duration"


def _assert_same(got, want, path="report"):
    assert type(got) is type(want) or {type(got), type(want)} <= {int, float}, path
    if isinstance(want, dict):
        assert got.keys() == want.keys(), path
        for k in want:
            _assert_same(got[k], want[k], f"{path}.{k}")
    elif isinstance(want, list):
        assert len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want)):
            _assert_same(g, w, f"{path}[{i}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12), path
    else:
        assert got == want, path


def test_evidence_checksums_and_pre_run_protocol_and_script_hashes():
    sums = {}
    for line in (EVIDENCE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        sums[rel] = digest
    assert set(sums) == {"run1/secs_duration.json", "synthetic_run1/secs_duration_tts.json"}
    for rel, digest in sums.items():
        assert sd.sha256_file(str(EVIDENCE / rel)) == digest, rel

    real = json.loads((EVIDENCE / "run1" / "secs_duration.json").read_text(encoding="utf-8"))
    assert real["inputs"]["protocol_sha256"] == sd.sha256_file(sd.PROTOCOL)
    assert real["inputs"]["script_sha256"] == sd.sha256_file(sd.__file__)
    assert real["inputs"]["archive_sha256"] == EXPECTED_SPEAKER_PINS

    syn = json.loads((EVIDENCE / "synthetic_run1" / "secs_duration_tts.json").read_text(encoding="utf-8"))
    assert syn["inputs"]["protocol_sha256"] == sd.sha256_file(sdt.PROTOCOL)
    assert syn["inputs"]["script_sha256"] == sd.sha256_file(sdt.__file__)
    artifacts = json.loads((ROOT / "artifacts.lock.json").read_text(encoding="utf-8"))
    assert syn["inputs"]["checkpoint_sha256"] == {k: artifacts[k]["sha256"] for k in sdt.CHECKPOINT_FILES}
    ref_lock = json.loads((ROOT / "eval" / "dataset" / "reference_voices.lock.json").read_text(encoding="utf-8"))["voices"]
    assert syn["inputs"]["reference_voice_sha256"] == {v: ref_lock[v]["clip_sha256"] for v in sdt.VOICES}


def test_committed_summaries_and_decisions_reproduce_from_trials():
    for rel, speakers in [
        ("run1/secs_duration.json", sd.SPEAKERS),
        ("synthetic_run1/secs_duration_tts.json", sdt.VOICES),
    ]:
        data = json.loads((EVIDENCE / rel).read_text(encoding="utf-8"))
        trials = {("full" if k == "full" else float(k)): v for k, v in data["trials"].items()}
        again = sd.analyse(trials, speakers)
        _assert_same(again["durations"], data["durations"], f"{rel}.durations")
        _assert_same(again["decisions"], data["decisions"], f"{rel}.decisions")
