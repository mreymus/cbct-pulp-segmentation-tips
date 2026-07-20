# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] — 2026-07-17

First public release accompanying the manuscript submission.

### Added
- Colab notebook running the TIPs pulp-segmentation pipeline end to end
  (DICOM → NIfTI → three-pass inference → NIfTI masks).
- `src/patch_tips.py`: the four compatibility patches as an importable,
  idempotent module (previously inline notebook code).
- Pinned `mamba_ssm`, `causal_conv1d` and TIPs commit for reproducibility.
- SHA256 verification of the downloaded weights archive.
- Streamed build output instead of buffered `capture_output`.
- Environment report cell for recording the exact runtime in the manuscript.
- NOTICE documenting TIPs' Apache-2.0 license and the modifications applied.

### Fixed
- `patch_torch_load` now checks each `torch.load(` call site individually
  instead of skipping any file that contains the string `weights_only`
  anywhere. The previous per-file check could leave a file with mixed patched
  and unpatched calls partially unpatched.

### Notes
- `TIPS_COMMIT` is pinned to e563c7f (TaoZhong11/TIPs, main, 2025-04-27).
- `WEIGHTS_SHA256` is left empty; Cell 4 prints the checksum on first download
  for the user to record.
- The pipeline processes one specimen per run (`CASE_ID`); batch processing is
  not implemented.
