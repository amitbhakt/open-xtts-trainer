# SECS vs clip length: results

Results for both pre-run protocols are kept here so [`PROTOCOL.md`](PROTOCOL.md) (`57f62b97…`) and
[`PROTOCOL_synthetic.md`](PROTOCOL_synthetic.md) (`5245241c…`) retain the exact bytes hashed before their runs.

## 1. Real speech (`PROTOCOL.md`, `run1/secs_duration.json`)

Run on 2026-12-01 on Modal (NVIDIA A100-SXM4-40GB, torch 2.14.1+cu130). Recorded hashes:
- `PROTOCOL.md`: `57f62b97d18549dd24d961ffde640cc7e0f919e64b5907dffd0381c260b91419`
- `scripts/secs_duration.py`: `67902dd7474d4e17d57a0701a129f304ab2f968435ceec29a5fd1e2ae1b63f94`
- Full output: `run1/secs_duration.json` (every trial score, enrolment and test utterance lists, archive hashes).

| Clip length | Mean target SECS [95% CI] | Drop vs full [95% CI] | AUC, all impostors [95% CI] | AUC, same-gender [95% CI] | EER, all | EER, same-gender |
|---|---|---|---|---|---|---|
| 0.5 s | 0.477 [0.468, 0.486] | 0.298 [0.289, 0.306] | 0.996 [0.995, 0.998] | 0.993 [0.990, 0.995] | 0.029 | 0.041 |
| 0.75 s | 0.564 [0.557, 0.572] | 0.210 [0.203, 0.217] | 0.999 [0.999, 1.000] | 0.999 [0.998, 0.999] | 0.014 | 0.019 |
| 1.0 s | 0.617 [0.610, 0.624] | 0.157 [0.151, 0.163] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.005 | 0.007 |
| 1.5 s | 0.686 [0.680, 0.692] | 0.089 [0.084, 0.093] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.001 | 0.002 |
| 2.0 s | 0.724 [0.720, 0.729] | 0.050 [0.047, 0.053] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 | 0.000 |
| 3.0 s | 0.763 [0.759, 0.767] | 0.012 [0.010, 0.013] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 | 0.000 |
| full (≥ 3 s) | 0.774 [0.771, 0.778] | — | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 | 0.000 |

**Decisions (`PROTOCOL.md` §4; `run1/secs_duration.json` → `durations.<subset>.<d>.secs_drop_vs_full_ci` for similarity level, `durations.<subset>.<d>.auc_drop_vs_full_ci` for discrimination):**
- **Similarity level:** shortest length within 0.02 of full = **3.0 s** (all and same-gender; 3.0 s drop upper bound `0.013`). At 2.0 s the drop is 0.050, 2.5 times the gate margin; at 1.0 s it is 0.157.
- **Discrimination:** shortest length with AUC drop upper bound within 0.01 of full = **0.5 s** (all impostors: upper bound `0.005473`) and **0.75 s** (same-gender: 0.5 s upper bound is `0.010197 > 0.01`; 0.75 s upper bound is `0.002110`).

**Reading:** ECAPA2 still tells these speakers apart on half-second clips, but the similarity value itself falls steeply as clips get shorter. A SECS difference between two systems is therefore confounded by any difference in the length of their outputs, and the project's 2 s headline cutoff still allows a length effect larger than its 0.02 gate margin. The task is easy (7 studio speakers), so the discrimination result is an upper bound.

---

## 2. Synthesised speech (`PROTOCOL_synthetic.md`, `synthetic_run1/secs_duration_tts.json`)

Run on 2026-12-01 on Modal (NVIDIA A100-SXM4-40GB, torch 2.14.1+cu130). Recorded hashes:
- `PROTOCOL_synthetic.md`: `5245241c92d240f13382758dc061e3cb9dafd47a846b24c2ce99ab697b175beb`
- `scripts/secs_duration_tts.py`: `60c212215ef33724323f8fbadd0a8f8ae9e6b501dbb0544f6c9df34b90203b8f`
- Shared analysis code (`scripts/secs_duration.py`, imported by `secs_duration_tts.py`): `67902dd7474d4e17d57a0701a129f304ab2f968435ceec29a5fd1e2ae1b63f94`
- All 150 takes were used (none under 3.0 s; trimmed length 6.8–14.2 s, median 9.2 s). Full output: `synthetic_run1/secs_duration_tts.json`.

| Clip length | Mean target SECS [95% CI] | Drop vs full take [95% CI] | Real-speech drop (`run1`) | AUC, all [95% CI] | AUC, same-gender [95% CI] | EER, all | EER, same-gender |
|---|---|---|---|---|---|---|---|
| 0.5 s | 0.374 [0.362, 0.387] | 0.247 [0.234, 0.259] | 0.298 | 0.977 [0.965, 0.985] | 0.948 [0.929, 0.965] | 0.067 | 0.113 |
| 0.75 s | 0.436 [0.424, 0.448] | 0.185 [0.174, 0.196] | 0.210 | 0.987 [0.976, 0.993] | 0.971 [0.955, 0.983] | 0.061 | 0.092 |
| 1.0 s | 0.477 [0.467, 0.487] | 0.145 [0.135, 0.154] | 0.157 | 0.993 [0.990, 0.996] | 0.982 [0.974, 0.989] | 0.053 | 0.074 |
| 1.5 s | 0.528 [0.520, 0.536] | 0.093 [0.085, 0.101] | 0.089 | 0.996 [0.993, 0.998] | 0.989 [0.983, 0.994] | 0.033 | 0.054 |
| 2.0 s | 0.555 [0.548, 0.562] | 0.066 [0.059, 0.073] | 0.050 | 0.998 [0.996, 0.999] | 0.994 [0.990, 0.998] | 0.026 | 0.041 |
| 3.0 s | 0.582 [0.575, 0.587] | 0.040 [0.034, 0.045] | 0.012 | 0.998 [0.997, 0.999] | 0.995 [0.992, 0.998] | 0.027 | 0.052 |
| full take | 0.621 [0.617, 0.625] | — | — | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | 0.007 | 0.007 |

**Decisions (`PROTOCOL_synthetic.md` §3; `synthetic_run1/secs_duration_tts.json` → `durations.<subset>.<d>.secs_drop_vs_full_ci` for similarity level, `durations.<subset>.<d>.auc_drop_vs_full_ci` for discrimination):**
- **Similarity level:** no tested length is within 0.02 of the full take: the answer is **longer than 3.0 s**. At 2 s the drop is 0.066 (3.3 times the margin), at 3 s 0.040.
- **Discrimination:** AUC drop upper bound within 0.01 of the full take from **1.5 s** (all impostors: 1.0 s upper bound `0.010189 > 0.01`; 1.5 s `0.006611`) and **2.0 s** (same-gender: 1.5 s upper bound `0.016528 > 0.01`; 2.0 s `0.009278`).

**Reading:** synthesised speech shows the same steep fall in SECS with clip length as real speech, at about the same size up to 1.5 s. The drop at 2–3 s is larger here, but "full" means a 7–14 s take here and a 3–5 s utterance in the real-speech study, so the two columns are not on the same scale beyond that. Discrimination is weaker on synthesised speech than on real speech at every short length.

---

## 3. Provenance notes (post-run review)

- **Protocols & run scripts preserved:** `PROTOCOL.md`, `PROTOCOL_synthetic.md`, `scripts/secs_duration.py`, and `scripts/secs_duration_tts.py` are kept at the exact bytes hashed by `run1` and `synthetic_run1` (`tests/test_secs_duration.py` verifies all four hashes and re-derives every summary and decision from the committed trial scores).
- **XTTS checkpoint files checked:** `PROTOCOL_synthetic.md` §2 wrote *"every file checked against `artifacts.lock.json` before loading"*; `scripts/secs_duration_tts.py` checks the 3 files loaded by `Xtts.load_checkpoint` (`model.pth`, `config.json`, `vocab.json`, matching `eval/provenance.py`), not the unused `mel_stats.pth`, `dvae.pth`, and `speakers_xtts.pth`.
- **Shared analysis script hash:** `synthetic_run1/secs_duration_tts.json` hashes `secs_duration_tts.py` (`60c21221…`) in `inputs.script_sha256`; its imported analysis module `scripts/secs_duration.py` (`67902dd7…`) is verified by `tests/test_secs_duration.py`.
- **ECAPA2 weights:** per `PROTOCOL.md` §3, both runs call `eval.metrics.SpeakerSimilarity` unchanged (`hf_hub_download("Jenthe/ECAPA2", "ecapa2.pt")` without a pinned revision or `ecapa2.pt` hash in `inputs`).
- **GPU provenance:** `scripts/secs_duration.py` queries `torch.cuda.get_device_name(0)` whenever CUDA is available; `run1` used the default `device="cuda"` on a single NVIDIA A100-SXM4-40GB, so its recorded `gpu` field matches the hardware used.
