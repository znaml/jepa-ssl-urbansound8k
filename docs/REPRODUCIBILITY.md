# Reproducibility audit

This document states precisely what this repository can and cannot reproduce, and why. It is based on a
line-by-line comparison of the thesis PDF, the original experiment scripts and this refactor.

## 1. What cannot be promised

**Bit-identical re-training of any stage cannot be guaranteed**, for reasons visible in the original scripts:

| # | Cause | Where |
|---|---|---|
| 1 | cuDNN autotuning is on and deterministic kernels are off on CUDA (`benchmark=True`, `deterministic=False`), and `torch.use_deterministic_algorithms` is never called, so the `CUBLAS_WORKSPACE_CONFIG` setting has no effect. | SSL/LP/FT script, device setup |
| 2 | All stages shared one process-wide RNG and one module-level DataLoader generator. A stage's shuffle order, dropout masks, mixup draws and new-head initialisation therefore depended on which stages had already run in that process. | SSL/LP/FT script; maturation script (global RNG, no loader generator) |
| 3 | Model construction order consumes RNG (JEPA projector/predictor/mask-token init, classifier-head init). Changing construction order changes the initial values even with the same seed. | any refactor, including this one |
| 4 | Unpinned libraries change features: librosa, noisereduce (3.x defaults to non-stationary gating), audiomentations/pyroomacoustics (RoomSimulator), scipy. | requirements |
| 5 | Single seed (42). The thesis itself notes that multi-seed variance was not measured. | thesis Section 5.3 |

This refactor fixes (2) going forward: every stage re-seeds at its start, so results no longer depend on stage
order. That makes the refactor self-consistent, but it **cannot** recreate the data order your original runs saw.
It also fixes (1) as an option (`run.deterministic: true`), at a speed cost, and records the environment (4) in
`runs/<name>/environment.json`.

## 2. What can be verified instead

Run `scripts/verify_reproduction.py` against your original artifacts.

* **Check 1, saved checkpoints.** Identical weights evaluated on identical folds must give identical
  predictions. EXACT (matches the thesis to 4 decimals) means the reported number is reproducible from the
  checkpoint. MISMATCH means the preprocessing or library stack differs from the one that produced the thesis
  (the most likely culprit is the contrast-channel resizing, see Section 3).
* **Check 2, maturation JSON.** Compares the saved JSON with thesis Table 4.1 (Pre35 and Rand35). Pre65 is not
  in that file, so it cannot be cross-checked from artifacts.
* **Check 3, resizer diagnostic.** Evaluates the supervised checkpoint under both contrast resizers.

```bash
python scripts/verify_reproduction.py \
    --data-root data/UrbanSound8K \
    --legacy-run-dir /path/to/jepa_ssl_run \
    --supervised-ckpt checkpoints/supervised_backbone.pth \
    --maturation-json /path/to/jepa_ssl_run/representation_maturation_35mask.json
```

Re-running training from the saved SSL checkpoints (`--stages probe finetune`) is expected to land within seed
noise of the thesis numbers, not on them. Quantify that noise with several seeds (`--seed N --set run.name=...`)
instead of assuming it.

## 3. Differences between the thesis text and the code

| Item | Thesis | Code | Effect |
|---|---|---|---|
| Contrast-channel resize | `torch.nn.functional.interpolate`, bilinear, `align_corners=False` (Section 3.3.3, Table 3.1) | Baseline script: interpolate. SSL / probe / fine-tune scripts: `scipy.ndimage.zoom(order=1)` | The backbone is trained on one contrast channel and the SSL pipeline feeds it another. On a toy 7-band example the two differ by up to 0.805 normalised units (mean 0.253). Real-data impact is unmeasured; Check 3 measures it. Both are selectable via `data.contrast_resize`. |
| Noise reduction | "stationary noise subtraction mode" (Section 3.2) | `noisereduce.reduce_noise(y, sr)` with defaults; `stationary=False` in noisereduce 3.0.3 | Wording or code needs aligning. Pin the noisereduce version. |
| Maturation probe | 10 epochs (Section 3.6.4, Table 4.1) | Maturation script: 10 epochs, no gradient clipping, fp32 evaluation. Main trainer: 20 epochs with clipping | Maturation configs in this repo reproduce the 10-epoch protocol. |
| Fine-tune "early stopping" | Section 3.6.3 | All 35 epochs run; the best-validation checkpoint is kept | Same results; terminology only. |
| EMA schedule | per training iteration, 14,160 steps (Eq. 3.40) | evaluated once per epoch | Only if the thesis is meant literally. |
| Attention block | pre-LayerNorm equations (3.31-3.32) | post-LayerNorm (`norm(x + attn(x))`) | Equations vs implementation. |
| "989,654 parameters" | "full backbone" | encoder only; classifier with head is 992,544 | Wording. |
| Baseline test accuracy | 89.3% (Section 4.1) vs 0.8865 (Table 4.3) | n/a | Internal inconsistency; Check 1 reports the true value. |

Confirmed matches (guarded by `tests/test_models.py`): encoder 989,654; online encoder 1,453,574; full JEPA
3,605,068 parameters.

## 4. Checklist before publishing

1. Run the verifier; keep `results/verification_report.json`.
2. Publish the checkpoints used in the thesis as a GitHub Release or Zenodo deposit (they are git-ignored).
3. Pin exact versions from the machine that produced the results (`pip freeze`) and keep
   `runs/*/environment.json`.
4. Decide on the contrast-resize question (Section 3) and state the answer in the README.
5. Report multi-seed results if you claim any difference smaller than the seed noise.
