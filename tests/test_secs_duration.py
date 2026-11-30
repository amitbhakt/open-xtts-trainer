"""SECS-vs-duration study (docs/evidence/secs_duration/PROTOCOL.md): locked inputs and analysis maths."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts import secs_duration as sd  # noqa: E402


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
    pins = sd.expected_pins()
    assert set(pins) == set(sd.SPEAKERS) and all(len(v) == 64 for v in pins.values())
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
