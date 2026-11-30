# Follow-up: does the same length effect hold for synthesised speech?

**Status: fixed before any run of this follow-up.** Written after the real-speech study (`PROTOCOL.md`, results in
its section 8) was seen. Its SHA-256 and the script's are recorded in the output. Changes after the first run are
deviations, listed in section 6.

## 1. Question

The real-speech study found that ECAPA2 similarity to a reference falls steeply as test clips get shorter
(−0.157 at 1 s, −0.050 at 2 s versus full length). TTS evaluations score synthesised speech, not real speech. This
follow-up repeats the same measurement on stock XTTS-v2 output, with the same crops and analysis, so the effect can
be stated for the setting where SECS is used as a quality metric.

## 2. Synthesis

- **Model:** stock XTTS-v2, every file checked against `artifacts.lock.json` before loading; loaded with the
  project's guard against the loader rewriting `model.pth` (F7).
- **Voices:** the 5 evaluation reference clips (`eval/reference_voices`, built by `scripts/fetch_reference_voices.py`
  and checked against `eval/dataset/reference_voices.lock.json`): `arctic_slt`, `arctic_clb` (female),
  `arctic_bdl`, `arctic_awb`, `arctic_ksp` (male). Each clip is both the voice prompt and the SECS reference, as in
  the project's TTS evaluation.
- **Text:** the 10 English `long_complex` sentences of the frozen eval set (`en_31`–`en_40`), so every take is long
  enough to crop.
- **Seeds:** 42, 123, 999; temperature 0.75, the harness's settings. 5 × 10 × 3 = 150 takes.
- A take is used only if its edge-trimmed length is at least 3.0 s; the number excluded is reported.

## 3. Measures and analysis

Identical to `PROTOCOL.md` sections 2–4, applied to the synthesised takes:
- each take is edge-trimmed and cut from its start to 0.5, 0.75, 1.0, 1.5, 2.0 and 3.0 s, plus the full take;
- target trial: a crop against its own voice's reference; non-target: against each other voice's reference;
- per duration: mean target SECS, AUC, EER, all and same-gender; 2,000 bootstrap resamples stratified by voice;
- **decisions:** the shortest duration whose drop in mean target SECS versus the full take has a 95% upper bound of
  at most 0.02, and the shortest whose AUC drop has an upper bound of at most 0.01.
- **Comparison with real speech (descriptive):** the drop at each duration is reported beside the real-speech drop.
  The two are not tested against each other: the voices, references and speech type differ.

## 4. What this does and does not show

It shows how SECS on XTTS-v2 output depends on clip length when content is held fixed (every crop of a take has
the same speaker, sentence and seed). It does not cover other TTS models, other encoders or other languages.

## 5. Run

```bash
caffeinate -i uvx modal run --detach scripts/modal_run_eval.py --gpu A100-40GB --evidence-dir runs/secs_duration_tts --cmd "python scripts/fetch_reference_voices.py && python scripts/secs_duration_tts.py --out_dir runs/secs_duration_tts"
```

## 6. Deviations

None yet.

## 7. Results (added after the run; sections 1–6 are unchanged)

Run on 2026-12-01 on Modal (NVIDIA A100-SXM4-40GB). The output records protocol SHA-256 `5245241c…` and script
SHA-256 `60c21221…`, noted before launch; the shared analysis code (`scripts/secs_duration.py`, `67902dd7…`) is the
same as in the real-speech run. All 150 takes were used (none under 3.0 s; trimmed length 6.8–14.2 s, median 9.2 s).
Full output: `synthetic_run1/secs_duration_tts.json`.

| Clip length | Mean target SECS | Drop vs full take [95% CI] | Real-speech drop (PROTOCOL.md §8) | AUC | EER | EER, same-gender |
|---|---|---|---|---|---|---|
| 0.5 s | 0.374 | 0.247 [0.234, 0.259] | 0.297 | 0.977 | 0.067 | 0.113 |
| 0.75 s | 0.436 | 0.185 [0.174, 0.196] | 0.210 | 0.987 | 0.061 | 0.092 |
| 1.0 s | 0.477 | 0.145 [0.135, 0.154] | 0.157 | 0.993 | 0.053 | 0.074 |
| 1.5 s | 0.528 | 0.093 [0.085, 0.101] | 0.089 | 0.996 | 0.033 | 0.054 |
| 2.0 s | 0.555 | 0.066 [0.059, 0.073] | 0.050 | 0.998 | 0.026 | 0.041 |
| 3.0 s | 0.582 | 0.040 [0.034, 0.045] | 0.012 | 0.998 | 0.027 | 0.052 |
| full take | 0.621 | — | — | 1.000 | 0.007 | 0.007 |

**Decisions (section 3):**
- **Similarity level:** no tested length is within 0.02 of the full take: the answer is **longer than 3.0 s**. At 2 s
  the drop is 0.066 (3.3 times the margin), at 3 s 0.040.
- **Discrimination:** AUC within 0.01 of the full take from **1.5 s** (all impostors) and **2.0 s** (same-gender).

**Reading:** synthesised speech shows the same steep fall in SECS with clip length as real speech, at about the
same size up to 1.5 s. The drop at 2–3 s is larger here, but "full" means a 7–14 s take here and a 3–5 s utterance in
the real-speech study, so the two columns are not on the same scale beyond that. Discrimination is weaker on
synthesised speech than on real speech at every short length.
