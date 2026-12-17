"""Generate the 4 Kaggle kernel directories (ipynb + kernel-metadata.json) and dataset-metadata files."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"C:\Vault 1\Frosty Coder\Projects\ARGUS-Eye-Disease Detection\dr")


def make_notebook(title: str, commands: list[str]) -> dict:
    setup_cell = """import os, sys, shutil, subprocess
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0.22", "albumentations==2.0.5"], check=True)

# Locate mounted cache_512 and code directories anywhere under /kaggle/input
input_root = Path("/kaggle/input")
manifest_matches = list(input_root.rglob("manifest.parquet"))
assert manifest_matches, f"manifest.parquet not found under {input_root}"
CACHE_DIR = manifest_matches[0].parent

train_matches = list(input_root.rglob("train_grader.py"))
assert train_matches, f"train_grader.py not found under {input_root}"
pkg_root = train_matches[0].parents[1]  # directory containing data/, models/, train/, infer/, eval/
SRC_DIR = Path("/kaggle/working/_code")
if SRC_DIR.exists():
    shutil.rmtree(SRC_DIR)
shutil.copytree(pkg_root, SRC_DIR / "dr")

ckpt_matches = list(input_root.rglob("m2_convnext_f0_ema.pt"))
CKPT_DIR = ckpt_matches[0].parent if ckpt_matches else Path("/kaggle/working")

print("CACHE_DIR:", CACHE_DIR)
print("SRC_DIR:", SRC_DIR)
print("CKPT_DIR:", CKPT_DIR)
sys.path.insert(0, str(SRC_DIR))
import timm, albumentations, dr
print("timm:", timm.__version__, "albumentations:", albumentations.__version__, "dinov3_avail:", timm.is_model("vit_large_patch16_dinov3.lvd1689m"))
"""
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [setup_cell]},
    ]
    for cmd in commands:
        code = f"""import os, shutil, subprocess, sys
env = os.environ.copy()
env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
env["PYTHONUNBUFFERED"] = "1"
env["NO_ALBUMENTATIONS_UPDATE"] = "1"
cmd = {cmd!r}
print("RUNNING:", " ".join(cmd), flush=True)
res = subprocess.run(cmd, env=env)
assert res.returncode == 0, f"Command failed with code {{res.returncode}}"
"""
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code]})

    cleanup_cell = """import shutil
from pathlib import Path
out = Path("/kaggle/working")
for p in out.rglob("ckpt_stage_a_ema.pt"):
    p.unlink(missing_ok=True)
for d in [out / "_tmp", out / "_code"]:
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)
print("Final /kaggle/working contents:")
for p in sorted(out.iterdir()):
    if p.is_file():
        print(f"  {p.name}: {p.stat().st_size / 1e6:.1f} MB")
"""
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [cleanup_cell]})
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def write_kernel(
    folder: Path,
    owner: str,
    slug: str,
    title: str,
    data_slug: str,
    code_slug: str,
    cmds: list[str],
    extra_sources: list[str] | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    nb_file = f"{slug}.ipynb"
    nb = make_notebook(title, cmds)
    (folder / nb_file).write_text(json.dumps(nb, indent=2), encoding="utf-8")

    ds_sources = [data_slug, code_slug] + (extra_sources or [])
    meta = {
        "id": f"{owner}/{slug}",
        "title": title,
        "code_file": nb_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "dataset_sources": ds_sources,
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
        "machine_shape": "NvidiaTeslaT4",
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    kdir = ROOT / "kaggle_kernels"

    # K1 (primary): Resume M2 Fold 0 + Blur Stress Test + Grad-CAM + Occlusion Audit (IQA already saved)
    k1_cmds = [
        [
            "torchrun", "--standalone", "--nproc_per_node=2",
            "{SRC_DIR}/dr/train/train_grader.py",
            "--member", "m2_convnext", "--fold", "0",
            "--cache_dir", "{CACHE_DIR}", "--out_dir", "/kaggle/working",
            "--resume_ckpt", "{CKPT_DIR}/m2_convnext_f0_ema.pt", "--resume_lr_scale", "0.5",
            "--stage_a_epochs", "4", "--stage_b_epochs", "2",
            "--epoch_size", "32000", "--num_workers", "4", "--seed", "42",
            "--max_train_minutes", "135", "--reserve_tta_minutes", "20",
            "--run_blur_test", "--run_gradcam",
        ],
    ]

    configs = [
        (
            kdir / "k1_iqa_m2_f0", "frostyanand", "argus-dr-iqa-and-m2-fold0", "ARGUS DR IQA and M2 Fold0",
            "frostyanand/argus-dr-demo-512", "frostyanand/argus-dr-code", k1_cmds, ["frostyanand/argus-dr-v1-ckpts"],
        ),
        (
            kdir / "k2_m3_f0", "frostyanand", "argus-dr-m3-effnetv2-fold0", "ARGUS DR M3 EffNetV2 Fold0",
            "frostyanand/argus-dr-demo-512", "frostyanand/argus-dr-code",
            [
                [
                    "torchrun", "--standalone", "--nproc_per_node=2",
                    "{SRC_DIR}/dr/train/train_grader.py",
                    "--member", "m3_effnet", "--fold", "0",
                    "--cache_dir", "{CACHE_DIR}", "--out_dir", "/kaggle/working",
                    "--resume_ckpt", "{CKPT_DIR}/m3_effnet_f0_ema.pt", "--resume_lr_scale", "0.5",
                    "--stage_a_epochs", "3", "--stage_b_epochs", "2",
                    "--epoch_size", "32000", "--num_workers", "4", "--seed", "42",
                    "--max_train_minutes", "135", "--reserve_tta_minutes", "20",
                ]
            ],
            ["frostyanand/argus-dr-v1-ckpts"],
        ),
        (
            kdir / "k3_m1_f0", "anuraganandsrm", "argus-dr-m1-dinov3-fold0", "ARGUS DR M1 DINOv3 Fold0",
            "anuraganandsrm/argus-dr-demo-512", "anuraganandsrm/argus-dr-code",
            [
                [
                    "torchrun", "--standalone", "--nproc_per_node=2",
                    "{SRC_DIR}/dr/train/train_grader.py",
                    "--member", "m1_dinov3", "--fold", "0",
                    "--cache_dir", "{CACHE_DIR}", "--out_dir", "/kaggle/working",
                    "--freeze_bottom_blocks", "12", "--layer_decay", "0.80",
                    "--stage_a_epochs", "6", "--stage_b_epochs", "2",
                    "--epoch_size", "24000", "--num_workers", "4", "--seed", "42",
                    "--max_train_minutes", "140", "--reserve_tta_minutes", "25",
                    "--save_embs",
                ]
            ],
            [],
        ),
        (
            kdir / "k4_m3_f1", "anuraganandsrm", "argus-dr-m3-effnetv2-fold1", "ARGUS DR M3 EffNetV2 Fold1",
            "anuraganandsrm/argus-dr-demo-512", "anuraganandsrm/argus-dr-code",
            [
                [
                    "torchrun", "--standalone", "--nproc_per_node=2",
                    "{SRC_DIR}/dr/train/train_grader.py",
                    "--member", "m3_effnet", "--fold", "1",
                    "--cache_dir", "{CACHE_DIR}", "--out_dir", "/kaggle/working",
                    "--stage_a_epochs", "4", "--stage_b_epochs", "2",
                    "--epoch_size", "32000", "--num_workers", "4", "--seed", "101",
                    "--max_train_minutes", "130", "--reserve_tta_minutes", "20",
                ]
            ],
            [],
        ),
    ]

    for folder, owner, slug, title, ds, cs, cmds, extra in configs:
        write_kernel(folder, owner, slug, title, ds, cs, cmds, extra_sources=extra)
        # Patch generated notebook cells so {SRC_DIR}/{CACHE_DIR}/{CKPT_DIR} expand cleanly
        nb_p = folder / f"{slug}.ipynb"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code" and "RUNNING:" in "".join(cell["source"]):
                src = "".join(cell["source"])
                src = src.replace(
                    'print("RUNNING:", " ".join(cmd), flush=True)',
                    'cmd = [c.format(SRC_DIR=str(SRC_DIR), CACHE_DIR=str(CACHE_DIR), CKPT_DIR=str(CKPT_DIR)) for c in cmd]\nprint("RUNNING:", " ".join(cmd), flush=True)',
                )
                cell["source"] = [src]
        nb_p.write_text(json.dumps(nb, indent=2), encoding="utf-8")

    # Dataset metadata files (PRIVATE!)
    for acct, owner in (("primary", "frostyanand"), ("secondary", "anuraganandsrm")):
        dmeta = ROOT / "outputs" / "qa" / f"_ds_meta_{acct}"
        dmeta.mkdir(parents=True, exist_ok=True)
        (dmeta / "data_meta.json").write_text(
            json.dumps({"title": "ARGUS DR Demo 512 Shards", "id": f"{owner}/argus-dr-demo-512", "licenses": [{"name": "other"}]}, indent=2),
            encoding="utf-8",
        )
        (dmeta / "code_meta.json").write_text(
            json.dumps({"title": "ARGUS DR Code", "id": f"{owner}/argus-dr-code", "licenses": [{"name": "MIT"}]}, indent=2),
            encoding="utf-8",
        )
    print("Generated all 4 Kaggle kernels and metadata templates.")


if __name__ == "__main__":
    main()
