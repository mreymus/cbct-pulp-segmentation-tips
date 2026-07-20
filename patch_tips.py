"""
patch_tips.py
Compatibility patches required to run TIPs (Zhong et al. 2025, Apache-2.0)
outside its originally specified environment.

TIPs specifies Ubuntu 20.04 / CUDA 11.8 / Python 3.10 / PyTorch 2.0.1.
Google Colab currently provides Python 3.12 / PyTorch 2.x / CUDA 12-13.
The four patches below bridge that gap. None of them touches the network
architecture, the trained weights, or the inference logic — they only restore
compatibility with newer PyTorch/Python APIs and remove a hard-coded input
size limit.

Patches
-------
1. torch.load(..., weights_only=False)
   PyTorch >= 2.6 defaults to weights_only=True; the TIPs checkpoints contain
   NumPy objects and fail to load. Applied recursively over nnunetv2/ with
   bracket counting, because the torch.load(...) calls span multiple lines.
2. Absolute nnUNet_results path
   TIPs.py sets a relative path ('nnResults/'), so nnU-Net cannot find the
   weights when invoked from another working directory.
3. Removal of the 600-voxel resampling limit
   TIPs skips resampling when any dimension exceeds 600 voxels. Clinical CBCT
   volumes (e.g. 640x640x767) would therefore bypass the resampling step.
4. Deactivation of monai-dependent trainers
   `from monai.networks.nets import SegResNet` raises
   AttributeError: 'FileFinder' object has no attribute 'find_module'
   under Python 3.12. These trainers are unused during TIPs inference.

Author:  Marcel Reymus, LMU Munich (ORCID 0000-0001-9040-5623)
License: MIT (this file). TIPs itself remains Apache-2.0 — see NOTICE.
"""

from __future__ import annotations

import os
import subprocess

__all__ = ["patch_torch_load", "patch_tips_py", "disable_monai_trainers", "apply_all"]


def patch_torch_load(directory: str) -> list[str]:
    """Append weights_only=False to every torch.load(...) call under `directory`.

    Uses bracket counting rather than a line-wise regex, because TIPs/nnU-Net
    wrap torch.load(...) across several lines with nested join(...) arguments.
    Individual call sites are checked (not whole files), so a file containing a
    mix of patched and unpatched calls is handled correctly.
    """
    patched: list[str] = []
    marker = "torch.load("

    for root, _dirs, files in os.walk(directory):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            with open(fpath, encoding="utf-8") as fh:
                content = fh.read()
            if marker not in content:
                continue

            out: list[str] = []
            i = 0
            changed = False
            while i < len(content):
                pos = content.find(marker, i)
                if pos == -1:
                    out.append(content[i:])
                    break
                out.append(content[i:pos + len(marker)])

                # find the matching closing bracket of this call
                depth = 0
                j = pos + len(marker)
                while j < len(content):
                    ch = content[j]
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        if depth == 0:
                            args = content[pos + len(marker):j]
                            out.append(args)
                            # per-call-site check instead of per-file
                            if "weights_only" not in args:
                                out.append(", weights_only=False")
                                changed = True
                            out.append(")")
                            i = j + 1
                            break
                        depth -= 1
                    j += 1
                else:
                    out.append(content[pos + len(marker):])
                    i = len(content)

            if changed:
                with open(fpath, "w", encoding="utf-8") as fh:
                    fh.write("".join(out))
                patched.append(os.path.relpath(fpath, directory))
    return patched


def patch_tips_py(tips_root: str) -> list[str]:
    """Fix the relative weights path and remove the 600-voxel resampling limit."""
    applied: list[str] = []
    tips_py = os.path.join(tips_root, "TIPs.py")
    with open(tips_py, encoding="utf-8") as fh:
        content = fh.read()

    old_path = "os.environ['nnUNet_results'] = 'nnResults/'"
    new_path = f"os.environ['nnUNet_results'] = '{tips_root}/nnResults/nnResults'"
    if old_path in content:
        content = content.replace(old_path, new_path)
        applied.append("absolute nnUNet_results path")

    old_lim = "    if all(dim <= 600 for dim in resampled_image.GetSize()):"
    new_lim = "    if True:  # patched: 600-voxel size limit removed"
    if old_lim in content:
        content = content.replace(old_lim, new_lim)
        applied.append("600-voxel resampling limit removed")

    with open(tips_py, "w", encoding="utf-8") as fh:
        fh.write(content)
    return applied


def disable_monai_trainers(tips_root: str) -> list[str]:
    """Rename every nnU-Net trainer importing monai to *.disabled.

    These trainers are not used for TIPs inference; under Python 3.12 their
    import raises AttributeError on monai's deprecated FileFinder.find_module.
    """
    disabled: list[str] = []
    trainer_dir = os.path.join(tips_root, "nnunetv2")

    r = subprocess.run(
        ["grep", "-rl", "from monai", trainer_dir, "--include=*.py"],
        capture_output=True, text=True,
    )
    for fpath in r.stdout.strip().splitlines():
        if fpath and os.path.exists(fpath) and not fpath.endswith(".disabled"):
            os.rename(fpath, fpath + ".disabled")
            disabled.append(os.path.relpath(fpath, tips_root))
    return disabled


def apply_all(tips_root: str, verbose: bool = True) -> dict:
    """Apply all four patches. Idempotent — safe to re-run."""
    report = {
        "torch_load": patch_torch_load(os.path.join(tips_root, "nnunetv2")),
        "tips_py": patch_tips_py(tips_root),
        "monai_disabled": disable_monai_trainers(tips_root),
    }
    if verbose:
        print(f"torch.load patched in {len(report['torch_load'])} file(s)")
        for item in report["tips_py"]:
            print(f"TIPs.py: {item}")
        print(f"monai trainers disabled: {len(report['monai_disabled'])}")
    return report


if __name__ == "__main__":
    import sys
    apply_all(sys.argv[1] if len(sys.argv) > 1 else "/content/TIPs")
