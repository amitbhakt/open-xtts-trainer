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
