# cbct-pulp-segmentation-tips

A reproducible Google Colab workflow for automated pulp cavity segmentation from dental CBCT volumes using **TIPs** (Tooth Instance and Pulp segmentation).

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![TIPs: Apache-2.0](https://img.shields.io/badge/TIPs-Apache--2.0-blue.svg)](NOTICE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mreymus/cbct-pulp-segmentation-tips/blob/main/notebooks/TIPs_pulp_segmentation_colab.ipynb)

This repository is **supplementary material** to:

> Reymus M. et al. *(manuscript under review)*.
> Citation will be updated upon publication — see [`CITATION.cff`](CITATION.cff).

## What this is — and what it is not

This is a **wrapper**, not a segmentation method. All segmentation is performed by TIPs:

> Zhong T, Ning Y, Wu X, Ye L, Li C, Zhang Y, Du Y. TIPs: Tooth instance and pulp segmentation based on hierarchical extraction and fusion of anatomical priors from cone-beam CT. *Artificial Intelligence in Medicine* 2025;169:103247. https://doi.org/10.1016/j.artmed.2025.103247 · https://github.com/TaoZhong11/TIPs

TIPs is used **as published**, with its pretrained weights and without retraining, fine-tuning or parameter tuning. This repository contributes only:

1. an executable Colab notebook wrapping the published pipeline end to end,
2. four documented compatibility patches (`src/patch_tips.py`) needed to run TIPs on a current Colab runtime,
3. version pinning and checksum verification for reproducibility.

**All credit for the method belongs to Zhong et al.** Please cite their paper if you use this workflow.

## Pipeline

```
DICOM ──dcm2niix──► NIfTI ──► TIPs (3 nnU-Net/U-Mamba passes) ──► NIfTI masks
```

| Pass | Output | Content |
|------|--------|---------|
| 1 | `_resample_teeth_binary` | binary tooth mask (backbone; source of the anatomical priors) |
| 2 | `_resample_teeth_instance` | per-tooth instance labels, FDI notation (guided by the Lateral Distance Gradient) |
| 3 | `_resample_pulps_segmentation` | binary pulp mask (guided by the Pulp Contour Gradient) |
| 3 | `_resample_pulps_instance` | pulp per tooth, labelled with the corresponding tooth ID |

TIPs internally resamples every volume to **0.3 mm isotropic** before inference — this is fixed by the published model and applies regardless of the native acquisition resolution. Files prefixed `_resample_*_input` are resampled intermediates, not results.

Load results in 3D Slicer via `File → Add Data`, importing as **Segmentation** (not Volume).

## Requirements

- Google account with Drive (~1 GB free)
- Colab runtime with **T4 GPU** (`Runtime → Change runtime type → T4 GPU`)
- CBCT export as flat DICOM (`000.dcm`, `001.dcm`, …)

No local installation. Everything else is built inside the Colab VM.

> **Data protection:** Colab runs on US infrastructure. Do not process identifiable patient data through this notebook without a legal basis for the transfer. The workflow was developed on anonymised specimen data.

## Your data stays in your account

The notebook mounts **your own** Google Drive in Cell 1 and reads/writes only under
`/content/drive/MyDrive/TIPs_CBCT/` in that account. No Google account ID, Drive ID or
personal folder ID is stored in this repository. The one Drive ID that appears in the
notebook (`WEIGHTS_GDRIVE_ID`) is the **TIPs authors' public weights archive**, taken from
the official TIPs README — not a private ID. You never touch anyone else's Drive.

## Usage

1. **Fork** this repository so the notebook clones the patch module from your own copy.
2. Open the notebook via the Colab badge (or `File → Open notebook → GitHub` in Colab).
3. `Runtime → Change runtime type → T4 GPU`.
4. In **Cell 0**, set `GITHUB_USER` to your handle. Optionally set `TIPS_COMMIT`,
   `WEIGHTS_SHA256` and `CASE_ID` (see the comments in that cell).
5. Place the DICOM series in `MyDrive/TIPs_CBCT/DICOM/` (one specimen per run; clear the
   folder between cases).
6. Run cells 1–5 in order.
7. Results appear in `MyDrive/TIPs_CBCT/Ergebnisse/`.

Copy the output of **Cell 2** into your methods section — it records the exact runtime (Python, PyTorch, CUDA, GPU) the results were produced on.

## Runtime

| Step | Duration |
|------|----------|
| Cell 3 — mamba_ssm CUDA build | **60–90 min per fresh VM** |
| Cell 4 — weights (from Drive cache) | ~30 s |
| Cell 5 — DICOM → NIfTI + 3-pass inference | ~10–20 min |
| Subsequent specimen, same session | ~15–25 min |

The build cost recurs on every new VM: Colab's pip cache does not survive a session. For more than a handful of specimens, snapshot an image with `mamba_ssm` prebuilt on an EU-hosted GPU provider instead.

## Compatibility patches

TIPs specifies Ubuntu 20.04 / CUDA 11.8 / Python 3.10 / PyTorch 2.0.1. A current Colab runtime provides Python 3.12 / PyTorch 2.x / CUDA 12–13. Four patches bridge the gap; none touches the architecture, the weights, the anatomical priors or the inference logic. They are documented in [`NOTICE`](NOTICE) and implemented in [`src/patch_tips.py`](src/patch_tips.py):

1. `torch.load(..., weights_only=False)` — PyTorch ≥ 2.6 changed the default; the TIPs checkpoints contain NumPy objects.
2. Absolute `nnUNet_results` path — TIPs.py uses a relative one.
3. Removal of the 600-voxel limit that would skip resampling for large clinical volumes.
4. Deactivation of monai-dependent nnU-Net trainers — unused during inference, and their import fails under Python 3.12.

**Caveat:** running a published model outside its specified environment is not guaranteed to be numerically identical. If exact equivalence matters for your study, reproduce one case on the specified stack (Python 3.10 / PyTorch 2.0.1 / CUDA 11.8) and compare.

## Troubleshooting

| Symptom | Cause / remedy |
|---------|----------------|
| GPU connection lost during Cell 3 | RAM overflow in the CUDA compile. Keep `MAX_JOBS=1`; re-run Cell 3 unchanged — completed steps are skipped. |
| `cannot import name '_center' from numpy._core.umath` | numpy was imported before the build. Restart the runtime and run cells in order. |
| `ModuleNotFoundError: No module named 'mamba_ssm'` | Cell 3 build did not complete. Check its output. |
| `FileFinder object has no attribute find_module` | Patch 4 did not apply — re-run Cell 3. |
| `0 cases that I would like to predict` | Stale predictions. Cell 5 step 3 clears them; verify the folders are empty. |
| Cell 5 appears to hang for minutes | Expected for large JPEG-compressed series. Timeouts (600 s / 1800 s) abort a genuine hang. |
| `unzip` waits at `[y]es [n]o [A]ll` | Use `-oq`, already set in Cell 4. |
| Colab free-tier GPU quota exhausted | Wait, or switch to Pay-As-You-Go. |

## Repository layout

```
├── notebooks/TIPs_pulp_segmentation_colab.ipynb   # the workflow
├── src/patch_tips.py                              # compatibility patches
├── docs/RUNBOOK_DE.md                             # operating manual (German)
├── docs/METHODS.md                                # methods paragraph as submitted
├── NOTICE                                         # TIPs attribution + modifications
├── CITATION.cff
├── CHANGELOG.md
└── LICENSE                                        # MIT (this wrapper only)
```

## License

This wrapper: **MIT** ([LICENSE](LICENSE)).
TIPs itself: **Apache-2.0**, © Tao Zhong et al. — see [NOTICE](NOTICE).
The TIPs weights are distributed by their authors and are not redistributed here.

## Author

**Marcel Reymus** — Department of Conservative Dentistry and Periodontology, LMU University Hospital, LMU Munich, Germany
[ORCID: 0000-0001-9040-5623](https://orcid.org/0000-0001-9040-5623)
