"""Live single-image inference CLI outputting exact Part J.7 JSON schema."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dr.data.augment import apply_ben_graham, make_fov_mask
from dr.data.preprocess import fov_crop_square
from dr.data.shard_dataset import apply_dihedral_view
from dr.eval.metrics import decode_grade
from dr.infer.calibrate import apply_temperature_probs, calibrated_corn_from_logits8, predict_conformal_aps_sets
from dr.models.backbones import DRGraderModel, IQAModel


def _to_tensor(rgb: np.ndarray, mask: np.ndarray, r_frac: float, mean, std, graham: bool) -> torch.Tensor:
    proc = apply_ben_graham(rgb, mask, r_frac) if graham else np.where(mask[..., None] > 0, rgb, 0)
    arr = proc.transpose(2, 0, 1).astype(np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32).reshape(3, 1, 1)) / np.array(std, dtype=np.float32).reshape(3, 1, 1)
    return torch.from_numpy(arr)


@torch.no_grad()
def predict_single_image(
    image_path: Path,
    models_dir: Path,
    calibration_path: Path,
    device: torch.device,
) -> dict:
    with open(calibration_path, "r") as f:
        cal = json.load(f)

    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return {"image_uid": image_path.stem, "status": "ungradable", "ungradable_reason": "decode_failed", "triage": "recapture"}
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    try:
        cropped, r_frac, _ = fov_crop_square(rgb, thr=10, out=512)
    except Exception:
        return {"image_uid": image_path.stem, "status": "ungradable", "ungradable_reason": "no_fov", "triage": "recapture"}

    mask = make_fov_mask(512, r_frac)

    # Gate 1: IQA
    iqa_ckpt = torch.load(models_dir / "iqa_ema.pt", map_location="cpu", weights_only=False)
    iqa = IQAModel(pretrained=False).to(device).eval()
    iqa.load_state_dict(iqa_ckpt["model"])
    x_iqa = _to_tensor(cropped, mask, r_frac, iqa_ckpt["mean"], iqa_ckpt["std"], graham=False).unsqueeze(0).to(device)
    p_iqa = torch.softmax(iqa(x_iqa).float(), dim=-1)[0].cpu().numpy()
    q_dict = {"good": float(p_iqa[0]), "usable": float(p_iqa[1]), "reject": float(p_iqa[2])}
    if float(p_iqa[2]) >= cal["tau_q"]:
        return {
            "image_uid": image_path.stem,
            "status": "ungradable",
            "ungradable_reason": "quality",
            "quality": q_dict,
            "triage": "recapture",
            "model_version": cal["model_version"],
            "calibration_hash": cal["calibration_hash"],
        }

    # Ensemble checkpoints
    ckpt_map = {
        "m1_dinov3_f0": models_dir / "m1_dinov3_f0_ema.pt",
        "m2_convnext_f0": models_dir / "m2_convnext_f0_ema.pt",
        "m2_convnext_f1": models_dir / "m2_convnext_f1_ema.pt",
        "m3_effnet_f0": models_dir / "m3_effnet_f0_ema.pt",
        "m3_effnet_f1": models_dir / "m3_effnet_f1_ema.pt",
    }

    per_s, per_cum, per_cls = {}, {}, {}
    m1_emb = None
    for mkey, ck_p in ckpt_map.items():
        if not ck_p.is_file():
            continue
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        img_sz = int(ck["img_size"])
        m = DRGraderModel(ck["member_key"], pretrained=False, override_model_name=ck["model_name"]).to(device).eval()
        m.load_state_dict(ck["model"])

        base_rgb = cv2.resize(cropped, (img_sz, img_sz), interpolation=cv2.INTER_AREA)
        base_m = make_fov_mask(img_sz, r_frac)
        views = torch.stack(
            [
                _to_tensor(apply_dihedral_view(base_rgb, v), apply_dihedral_view(base_m, v), r_frac, ck["mean"], ck["std"], graham=(ck["member_key"] == "m3_effnet"))
                for v in range(8)
            ],
            dim=0,
        ).to(device)
        out = m(views, return_feat=(mkey.startswith("m1_")))
        s_hat = float(out["s_hat"].float().mean().item())
        z8 = out["ord_logits"].float().cpu().numpy()[None, :, :]
        cum, cls_p, ey = calibrated_corn_from_logits8(z8, cal["temperatures_ord"][mkey])
        per_s[mkey] = 0.5 * s_hat + 0.5 * float(ey[0])
        per_cum[mkey] = cum[0]
        per_cls[mkey] = cls_p[0]
        if mkey.startswith("m1_"):
            m1_emb = out["feat"].float().mean(dim=0, keepdim=True).cpu().numpy()

    # Family equal average
    fams = {"m1": [], "m2": [], "m3": []}
    for k in per_s:
        fams[k[:2]].append(k)
    fam_s = [np.mean([per_s[k] for k in ks]) for ks in fams.values() if ks]
    fam_cum = [np.mean([per_cum[k] for k in ks], axis=0) for ks in fams.values() if ks]
    fam_cls = [np.mean([per_cls[k] for k in ks], axis=0) for ks in fams.values() if ks]
    s_ens = float(np.mean(fam_s))
    cum_ens = np.mean(fam_cum, axis=0)
    cls_ens = np.mean(fam_cls, axis=0)
    cls_ens /= cls_ens.sum()
    sigma_s = float(np.std(list(per_s.values())))

    p_ref = float(cum_ens[1])
    p_vt = float(cum_ens[2])
    grade = int(decode_grade(np.array([s_ens]))[0])
    art_p = models_dir / "cal_artifacts.pkl"
    art = None
    if art_p.is_file():
        with open(art_p, "rb") as f:
            art = pickle.load(f)

    if cal.get("stacker_active") and art is not None and art.get("reg_models"):
        import pandas as pd
        from dr.infer.stacker import STACKER_FEATURE_COLS
        row_x = pd.DataFrame([{
            "s": s_ens,
            "p_gt0": float(cum_ens[0]),
            "p_gt1": float(cum_ens[1]),
            "p_gt2": float(cum_ens[2]),
            "p_gt3": float(cum_ens[3]),
            "sigma_s": sigma_s,
            "iqa_p_good": float(p_iqa[0]),
            "iqa_p_usable": float(p_iqa[1]),
            "iqa_p_reject": float(p_iqa[2]),
            "fellow_s": np.nan,
            "fellow_p_gt0": np.nan,
            "fellow_p_gt1": np.nan,
            "fellow_p_gt2": np.nan,
            "fellow_p_gt3": np.nan,
            "fellow_iqa_p_reject": np.nan,
            "abs_s_diff": np.nan,
            "eye_is_left": 0.0,
            "eye_is_right": 0.0,
        }])[STACKER_FEATURE_COLS]
        s_ens = float(np.mean([m.predict(row_x)[0] for m in art["reg_models"]]))
        p_ref_raw = float(np.mean([m.predict_proba(row_x)[0, 1] for m in art["cls_models"]]))
        if art.get("platt_lr") is not None:
            from dr.infer.calibrate import apply_platt_scaler
            p_ref = float(apply_platt_scaler(art["platt_lr"], np.array([p_ref_raw]))[0])
        else:
            p_ref = p_ref_raw
        grade = int(decode_grade(np.array([s_ens]))[0])

    referable = p_ref >= cal["t_ref"]
    vtdr = p_vt >= cal["t_vt"]
    grade_flagged = bool(referable and grade <= 1)

    ood_score = 0.0
    if art is not None and m1_emb is not None and art.get("ood_model") is not None:
        ood_score = float(art["ood_model"].score(m1_emb)[0])

    cls_ens = apply_temperature_probs(cls_ens[None, :], cal.get("ens_temperature", 1.0))[0]
    cset = predict_conformal_aps_sets(cls_ens[None, :], cal["aps_q_hat"])[0]
    straddles = any(c <= 1 for c in cset) and any(c >= 2 for c in cset)
    sev_guard = any(per_cum[k][2] >= 0.5 for k in per_cum) and grade <= 1
    inconsistent_neg = (not referable) and grade >= 2
    abstain = straddles or (sigma_s > cal["sigma_thr"]) or (ood_score > cal["ood_thr"]) or sev_guard or inconsistent_neg

    status = "abstain" if abstain else "graded"
    triage = "human_grader" if abstain else ("urgent_refer" if vtdr else ("refer" if referable else "rescreen_12m"))

    return {
        "image_uid": image_path.stem,
        "status": status,
        "ungradable_reason": None,
        "quality": q_dict,
        "grade": grade,
        "grade_flagged": grade_flagged,
        "grade_probs": [round(float(x), 4) for x in cls_ens],
        "p_referable": round(p_ref, 4),
        "referable": bool(referable),
        "p_vtdr": round(p_vt, 4),
        "vtdr": bool(vtdr),
        "p_dme_surrogate": None,
        "confounders": {},
        "uncertainty": {"sigma_s": round(sigma_s, 4), "conformal_set": cset, "ood_score": round(ood_score, 4)},
        "triage": triage,
        "model_version": cal["model_version"],
        "calibration_hash": cal["calibration_hash"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ARGUS DR Grading Single-Image CLI")
    parser.add_argument("image", type=Path)
    parser.add_argument("--models_dir", type=Path, default=ROOT / "outputs" / "models")
    parser.add_argument("--calibration", type=Path, default=ROOT / "outputs" / "calibration.json")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = predict_single_image(args.image, args.models_dir, args.calibration, device)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
