# How long must a clip be for ECAPA2 speaker similarity (SECS) to be reliable?

**Status: fixed before any run.** The SHA-256 of this file and of `scripts/secs_duration.py` is recorded in the
run's output, so the run is tied to this exact version. Changes after the first run are deviations, listed in
section 7 with their reason.

## 1. Question

TTS evaluations score speaker similarity (SECS: cosine similarity of ECAPA2 embeddings) on synthesised clips of
very different lengths, including one-word utterances under one second. If SECS drifts or loses discriminative power
on short clips, comparisons across systems or prompt sets that differ in clip length are confounded. This study
measures, on real speech where speaker identity is known, how SECS behaves as the clip gets shorter.

## 2. Data (all inputs hash-pinned before this protocol)

- **Speakers:** 7 CMU ARCTIC speakers whose archives are already pinned in the repository:
  `slt`, `clb` (female; US English), `bdl` (male; US), `awb` (male; Scottish), `ksp` (male; Indian English) from
  `eval/dataset/reference_voices.lock.json`, and `rms` (male; US), `jmk` (male; Canadian) from
  `docs/evidence/phase6_heldout/source_pins.json`. The script refuses any archive whose SHA-256 differs.
- **Enrolment clip per speaker:** whole, edge-trimmed `arctic_b` utterances in order from `arctic_b0001`, joined
  with 0.25 s gaps until 6–10 s (`eval.reference_voices.assemble_clip`, the procedure used for the evaluation
  reference voices).
- **Test utterances per speaker:** the first 60 utterances in `arctic_a0100`–`arctic_a0399`, in order, whose
  edge-trimmed length is at least 3.0 s. Disjoint from the enrolment utterances and from `arctic_a0001`–`a0022`,
  which other parts of the project use.
- **Crops:** each test utterance is edge-trimmed (frames 40 dB below its peak) and cut from its start to
  0.5, 0.75, 1.0, 1.5, 2.0 and 3.0 s, plus the full trimmed utterance. Every utterance contributes to every duration,
  so durations are paired.

## 3. Trials and measures

- **Target trial:** a test crop against its own speaker's enrolment clip. 420 per duration (7 × 60).
- **Non-target trial:** a test crop against each other speaker's enrolment clip. 2,520 per duration.
- SECS uses `eval.metrics.SpeakerSimilarity` (ECAPA2, 16 kHz), unchanged.
- Per duration:
  1. mean target SECS;
  2. AUC of target vs non-target SECS (Mann–Whitney);
  3. equal error rate (EER);
  4. the same AUC and EER over same-gender non-targets only (harder impostors).
- **Intervals:** 2,000 bootstrap resamples (seed 0) of test utterances, stratified by speaker; 95% percentile
  intervals. Differences against the full-length clip are paired (the same utterances in each resample).

## 4. Decisions, fixed in advance

- **Similarity level:** the shortest duration at which the upper end of the 95% interval of
  `mean target SECS(full) − mean target SECS(d)` is at most **0.02**, the SECS margin used by the project's TTS gates.
  Below that duration, length alone shifts SECS by more than a gate margin.
- **Discrimination:** the shortest duration at which the upper end of the 95% interval of `AUC(full) − AUC(d)` is at
  most **0.01**.
- Both are reported for all speakers and for same-gender non-targets. If no tested duration meets a criterion, the
  answer is "longer than 3.0 s".

## 5. What this does and does not show

It characterises the metric on read, studio-quality English from 7 speakers. It does not measure synthesised
speech, other languages or other encoders, and 7 speakers give wide intervals for between-speaker effects. The
interval method resamples utterances within speakers, so it reflects utterance variation, not speaker sampling.

## 6. Run

One Modal A100-40GB container (`scripts/modal_run_eval.py`), from a checkout without private files:

```bash
caffeinate -i uvx modal run --detach scripts/modal_run_eval.py --gpu A100-40GB --evidence-dir runs/secs_duration --cmd "python scripts/secs_duration.py --out_dir runs/secs_duration"
```

The script refuses to overwrite an existing result. No audio leaves the container; only the JSON results do.

## 7. Deviations

None yet.

## 8. Results (added after the run; sections 1–7 are unchanged)

Run on 2026-12-01 on Modal (NVIDIA A100-SXM4-40GB, torch 2.14.1+cu130). The output records protocol SHA-256
`57f62b97…` and script SHA-256 `67902dd7…`, the hashes noted before launch; this protocol was not committed before
the run, so its timing rests on those recorded hashes, not on a public timestamp. Full output: `run1/secs_duration.json`
(every trial score, enrolment and test utterance lists, archive hashes).

| Clip length | Mean target SECS [95% CI] | Drop vs full [95% CI] | AUC, all impostors | EER, all | EER, same-gender |
|---|---|---|---|---|---|
| 0.5 s | 0.477 [0.468, 0.486] | 0.297 [0.289, 0.306] | 0.996 | 0.029 | 0.041 |
| 0.75 s | 0.564 [0.557, 0.572] | 0.210 [0.203, 0.217] | 0.999 | 0.014 | 0.019 |
| 1.0 s | 0.617 [0.610, 0.624] | 0.157 [0.151, 0.163] | 1.000 | 0.005 | 0.007 |
| 1.5 s | 0.686 [0.680, 0.692] | 0.089 [0.084, 0.093] | 1.000 | 0.001 | 0.002 |
| 2.0 s | 0.724 [0.720, 0.729] | 0.050 [0.047, 0.053] | 1.000 | 0.000 | 0.000 |
| 3.0 s | 0.763 [0.759, 0.767] | 0.011 [0.010, 0.013] | 1.000 | 0.000 | 0.000 |
| full (≥ 3 s) | 0.774 [0.771, 0.778] | — | 1.000 | 0.000 | 0.000 |

**Decisions (section 4):**
- **Similarity level:** shortest length within 0.02 of full = **3.0 s** (all and same-gender). At 2.0 s the drop is
  0.050, 2.5 times the gate margin; at 1.0 s it is 0.157.
- **Discrimination:** shortest length with AUC within 0.01 of full = **0.5 s** (all impostors) and **0.75 s**
  (same-gender).

**Reading:** ECAPA2 still tells these speakers apart on half-second clips, but the similarity value itself falls
steeply as clips get shorter. A SECS difference between two systems is therefore confounded by any difference in
the length of their outputs, and the project's 2 s headline cutoff still allows a length effect larger than its
0.02 gate margin. The task is easy (7 studio speakers), so the discrimination result is an upper bound.
