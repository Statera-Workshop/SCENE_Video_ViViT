# SCENE_Video_ViViT (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `representation.feature_embedding` |
| Learning paradigm (method) | supervised (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **fail** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this method did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - not above the random-weight network, R2 not positive, or not repeatable
- mean R2 (speed, yaw rate): **-1.3728** (reference: -0.9962)
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it work

Have you used this method successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings or code changes that made it work,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | KITTI-MOTS clips with OXTS speed and yaw rate |
| Verdict | **fail** - not above the random-weight network, R2 not positive, or not repeatable |
| Metric | mean R2 (speed, yaw rate) = **-1.3728** (reference: chance / trivial baseline = -0.9962) |
| Compute | 0.01 GPU-h on one RTX 4090, seed 777 |


## Notes

ViViT-B/16x2, factorised encoder paper model 1 (Arnab et al. 2021); google/vivit-b-16x2-kinetics400; 623 / 307 clips of 32 frames, step 1; R2 speed 0.386, yaw rate -3.131 (random weights -0.086, -1.907); seed 777

## Method and Workshop deviations

See the docstring at the top of `code/video_probe.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/video_probe.py --model vivit
python - <<'EOF'
import json; print(json.load(open("runs/video_vivit/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
