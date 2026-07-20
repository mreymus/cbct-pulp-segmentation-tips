# Methods — CBCT pulp segmentation

Paragraph describing the CBCT pulp segmentation step as reported in the associated
manuscript. Reproduced here so that users can verify the correspondence between the
published text and the code in this repository.

---

Pulp cavities were segmented from the CBCT datasets using TIPs (Tooth Instance and Pulp
segmentation), a publicly available deep-learning framework combining convolutional
encoders with hierarchical fusion Mamba (state-space) models and anatomical priors
(Zhong et al., 2025). TIPs was applied out of the box with the pretrained weights provided
by its authors; no retraining, fine-tuning or parameter tuning was performed. DICOM series
were converted to NIfTI using dcm2niix, and the volumes were processed by the published
three-stage cascade: a backbone network first generated a binary tooth mask, from which a
Lateral Distance Gradient (position prior) and a Pulp Contour Gradient (shape prior) were
derived; these priors were then fused with the CBCT data to yield tooth instance
segmentation and a semantic pulp mask, whose product produced the pulp instance
segmentation labelled according to the FDI notation. As specified by the framework, all
volumes were internally resampled to an isotropic voxel size of 0.3 mm prior to inference.
Inference was executed on an NVIDIA Tesla T4 GPU in Google Colab. Minor source-code
modifications were required to run the framework on a current Python/PyTorch runtime
(adjustment of the torch.load default introduced in PyTorch 2.6, deactivation of unused
monai-dependent trainer modules incompatible with Python 3.12, replacement of a relative
model path, and removal of a hard-coded 600-voxel limit that would otherwise bypass the
resampling step for clinical field-of-view volumes); these modifications affected neither
the network architecture, the trained weights, the anatomical priors, nor the inference
logic. The complete workflow, including the exact patch set and pinned dependency
versions, is available on GitHub under the MIT license
(https://github.com/mreymus/cbct-pulp-segmentation-tips); TIPs itself is distributed
under the Apache-2.0 license.

---

## Mapping: manuscript statement → code

| Manuscript statement | Implementation |
|---|---|
| TIPs applied with pretrained weights, no retraining | Cell 4 downloads the authors' weights archive; no training code is invoked |
| DICOM → NIfTI via dcm2niix | Cell 5, step 1 |
| Three-stage cascade, FDI-labelled pulp instances | `TIPs.py` (unmodified logic), Cell 5 step 4 |
| Internal resampling to 0.3 mm isotropic | `TIPs.py`, published behaviour |
| NVIDIA Tesla T4, Google Colab | Cell 2 records the exact runtime |
| torch.load default adjusted | `patch_tips.patch_torch_load` |
| monai-dependent trainers deactivated | `patch_tips.disable_monai_trainers` |
| Relative model path replaced | `patch_tips.patch_tips_py` |
| 600-voxel limit removed | `patch_tips.patch_tips_py` |

## Reference

Zhong T, Ning Y, Wu X, Ye L, Li C, Zhang Y, Du Y. TIPs: Tooth instance and pulp
segmentation based on hierarchical extraction and fusion of anatomical priors from
cone-beam CT. *Artificial Intelligence in Medicine* 2025;169:103247.
https://doi.org/10.1016/j.artmed.2025.103247
