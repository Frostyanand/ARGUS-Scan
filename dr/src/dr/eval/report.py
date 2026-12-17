"""End-to-end Stage C stacker, Set C calibration, frozen evaluation, stress tests, plots, and demo report."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, auc, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dr.eval.metrics import (
    binary_metrics_at_threshold,
    decode_grade,
    grading_metrics,
    patient_cluster_bootstrap,
)
from dr.infer.calibrate import (
    MahalanobisOOD,
    apply_decision_rules,
    apply_platt_scaler,
    apply_temperature_probs,
    calibrated_corn_from_logits8,
    choose_iqa_threshold,
    choose_referral_threshold,
    fit_conformal_aps_quantile,
    fit_ensemble_temperature,
    fit_platt_scaler,
    fit_temperature_corn,
)
from dr.infer.stacker import fit_and_gate_stacker, predict_stacker


def load_member_outputs(kaggle_dir: Path) -> dict[str, dict]:
    """Discover and load available model outputs from k1..k4 directories."""
    patterns = {
        "m1_dinov3_f0": ("k3", "m1_dinov3_f0"),
        "m2_convnext_f0": ("k1", "m2_convnext_f0"),
        "m2_convnext_f1": ("k4", "m2_convnext_f1"),
        "m3_effnet_f0": ("k2", "m3_effnet_f0"),
        "m3_effnet_f1": ("k4_m3_f1", "m3_effnet_f1"),
    }
    loaded = {}
    for key, (kfolder, prefix) in patterns.items():
        d = kaggle_dir / kfolder
        eval_p = d / f"{prefix}_eval_preds.parquet"
        eval_l = d / f"{prefix}_eval_logits8.npz"
        oof_p = d / f"{prefix}_oof_preds.parquet"
        oof_l = d / f"{prefix}_oof_logits8.npz"
        if eval_p.is_file() and eval_l.is_file():
            ev_df = pd.read_parquet(eval_p)
            ev_npz = np.load(eval_l, allow_pickle=True)
            item = {
                "eval_df": ev_df,
                "eval_logits8": ev_npz["ord_logits8"],
                "eval_uids": ev_npz["image_uid"],
            }
            if oof_p.is_file() and oof_l.is_file():
                oof_df = pd.read_parquet(oof_p)
                oof_npz = np.load(oof_l, allow_pickle=True)
                item["oof_df"] = oof_df
                item["oof_logits8"] = oof_npz["ord_logits8"]
                item["oof_uids"] = oof_npz["image_uid"]
            loaded[key] = item
            print(f"Loaded {key}: eval={len(ev_df)}, oof={len(item.get('oof_df', []))}")
        else:
            print(f"WARNING: missing outputs for {key} in {d}")
    if not loaded:
        raise RuntimeError("No trained model outputs found!")
    return loaded


def align_by_uid(target_uids: np.ndarray, src_uids: np.ndarray, arr: np.ndarray) -> np.ndarray:
    uid_pos = {str(u): i for i, u in enumerate(src_uids)}
    idx = [uid_pos[str(u)] for u in target_uids]
    return arr[idx]


def ensemble_predictions(
    uids: np.ndarray,
    loaded: dict[str, dict],
    temps: dict[str, float],
    split_type: str = "eval",
) -> dict[str, np.ndarray]:
    """Compute equal-family-weighted ensemble predictions for given uids."""
    families = {
        "m1": [k for k in loaded if k.startswith("m1_")],
        "m2": [k for k in loaded if k.startswith("m2_")],
        "m3": [k for k in loaded if k.startswith("m3_")],
    }
    active_fams = {f: ks for f, ks in families.items() if ks}

    per_model_s = {}
    per_model_cum = {}
    per_model_cls = {}

    for mkey, item in loaded.items():
        df_key = f"{split_type}_df"
        lg_key = f"{split_type}_logits8"
        u_key = f"{split_type}_uids"
        if df_key not in item:
            continue
        mdf = item[df_key]
        s_hat = align_by_uid(uids, mdf["image_uid"].to_numpy(), mdf["s_hat"].to_numpy(dtype=np.float32))
        logits8 = align_by_uid(uids, item[u_key], item[lg_key])
        cum, cls_p, ey = calibrated_corn_from_logits8(logits8, temps[mkey])
        s_m = 0.5 * s_hat + 0.5 * ey
        per_model_s[mkey] = s_m
        per_model_cum[mkey] = cum
        per_model_cls[mkey] = cls_p

    # Family-level average then equal mean across families
    fam_s, fam_cum, fam_cls = [], [], []
    for f, mkeys in active_fams.items():
        present = [k for k in mkeys if k in per_model_s]
        if present:
            fam_s.append(np.mean([per_model_s[k] for k in present], axis=0))
            fam_cum.append(np.mean([per_model_cum[k] for k in present], axis=0))
            fam_cls.append(np.mean([per_model_cls[k] for k in present], axis=0))

    ens_s = np.mean(fam_s, axis=0).astype(np.float32)
    ens_cum = np.mean(fam_cum, axis=0).astype(np.float32)
    ens_cls = np.mean(fam_cls, axis=0).astype(np.float32)
    ens_cls /= ens_cls.sum(axis=-1, keepdims=True).clamp_min(1e-8) if hasattr(ens_cls, "clamp_min") else np.clip(ens_cls.sum(axis=-1, keepdims=True), 1e-8, None)

    all_s = np.stack([per_model_s[k] for k in sorted(per_model_s)], axis=1)
    sigma_s = np.std(all_s, axis=1).astype(np.float32)
    member_p_gt2 = np.stack([per_model_cum[k][:, 2] for k in sorted(per_model_cum)], axis=1).astype(np.float32)

    return {
        "s": ens_s,
        "cum_probs": ens_cum,
        "class_probs": ens_cls,
        "sigma_s": sigma_s,
        "member_p_gt2": member_p_gt2,
    }


def evaluate_subset(
    name: str,
    df_sub: pd.DataFrame,
    dec: dict,
    p_ref: np.ndarray,
    p_vt: np.ndarray,
    s_star: np.ndarray,
    t_ref: float,
    t_vt: float,
    rdr_col: str = "y_rdr",
    n_boot: int = 2000,
) -> dict:
    """Evaluate grading, rDR, vtDR, safety, and abstention metrics on a cohort."""
    grad_m = df_sub["gradable"].to_numpy() == 1
    non_rej = dec["status"] != "ungradable"
    use_a = grad_m & non_rej

    y_g = df_sub.loc[use_a, "grade"].astype(int).to_numpy()
    sc_a = s_star[use_a]
    pr_a = p_ref[use_a]
    pv_a = p_vt[use_a]
    yr_a = df_sub.loc[use_a, rdr_col].astype(int).to_numpy()
    yv_a = ((df_sub.loc[use_a, "grade"].astype(int) >= 3) | (df_sub.loc[use_a, "dme"].fillna(0).astype(int) == 1)).astype(int).to_numpy()

    g_res = grading_metrics(y_g, sc_a)
    rdr_res = binary_metrics_at_threshold(yr_a, pr_a, t_ref)
    vtdr_res = binary_metrics_at_threshold(yv_a, pv_a, t_vt)
    boot = patient_cluster_bootstrap(
        df_sub.loc[use_a, "patient_id"].to_numpy(),
        y_g,
        yr_a,
        sc_a,
        pr_a,
        t_ref,
        n_boot=n_boot,
    )

    # Abstention & non-abstained metrics
    graded_only = dec["status"] == "graded"
    abstain_mask = dec["status"] == "abstain"
    abstain_rate = float(abstain_mask[grad_m].mean()) if grad_m.any() else 0.0
    ungradable_rate = float((dec["status"] == "ungradable").mean())

    non_abs_use = grad_m & graded_only
    non_abs_qwk = grading_metrics(df_sub.loc[non_abs_use, "grade"].astype(int).to_numpy(), s_star[non_abs_use])["qwk"] if non_abs_use.any() else float("nan")
    non_abs_rdr = binary_metrics_at_threshold(df_sub.loc[non_abs_use, rdr_col].astype(int).to_numpy(), p_ref[non_abs_use], t_ref) if non_abs_use.any() else {}

    # Grade 4 PDR auto-cleared check (Part J.6): true grade 4, status=="graded", referable==False
    g4_mask = grad_m & (df_sub["grade"].fillna(-1).to_numpy() == 4)
    g4_autoclear = g4_mask & graded_only & (~dec["referable"])
    g4_autoclear_uids = df_sub.loc[g4_autoclear, "image_uid"].tolist()
    g4_autoclear_rate = float(g4_autoclear.sum() / max(1, int(g4_mask.sum())))

    # Screening convention (b): ungradable images counted as referable positives
    # Note: for gradable==0 without true grade, treat true as positive in screening audit or check actual label
    yr_all = np.where(df_sub["gradable"].to_numpy() == 1, df_sub[rdr_col].fillna(0).to_numpy(), 1).astype(int)
    pred_scr = np.where(dec["status"] == "ungradable", 1, (p_ref >= t_ref).astype(int))
    tp_b = int(((yr_all == 1) & (pred_scr == 1)).sum())
    fn_b = int(((yr_all == 1) & (pred_scr == 0)).sum())
    tn_b = int(((yr_all == 0) & (pred_scr == 0)).sum())
    fp_b = int(((yr_all == 0) & (pred_scr == 1)).sum())

    return {
        "name": name,
        "n_total": int(len(df_sub)),
        "n_eval_a": int(use_a.sum()),
        "ungradable_rate": ungradable_rate,
        "abstain_rate": abstain_rate,
        "grading": g_res,
        "rdr": rdr_res,
        "vtdr": vtdr_res,
        "bootstrap": boot,
        "non_abstained_qwk": float(non_abs_qwk),
        "non_abstained_rdr_sens": float(non_abs_rdr.get("sens", float("nan"))),
        "non_abstained_rdr_spec": float(non_abs_rdr.get("spec", float("nan"))),
        "g4_total": int(g4_mask.sum()),
        "g4_autocleared_count": int(g4_autoclear.sum()),
        "g4_autocleared_rate": g4_autoclear_rate,
        "g4_autocleared_uids": g4_autoclear_uids,
        "screening_conv_b": {
            "sens": float(tp_b / max(1, tp_b + fn_b)),
            "spec": float(tn_b / max(1, tn_b + fp_b)),
        },
    }


def make_plots(
    fig_dir: Path,
    results: dict[str, dict],
    eval_df: pd.DataFrame,
    p_ref: np.ndarray,
    dec: dict,
    sigma_s: np.ndarray,
    s_star: np.ndarray,
    blur_summary: pd.DataFrame | None,
    gradcam_npz: Path | None,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})

    # 1) Confusion matrices (Internal Test, Messidor-2, IDRiD)
    cm_keys = [k for k in ("int_test", "Messidor-2", "IDRiD") if k in results]
    fig, axes = plt.subplots(1, len(cm_keys), figsize=(4.5 * len(cm_keys), 4.0))
    if len(cm_keys) == 1:
        axes = [axes]
    for ax, k in zip(axes, cm_keys):
        cm = np.array(results[k]["grading"]["cm"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.0f}%)", ha="center", va="center", fontsize=7,
                        color="white" if cm_norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("Predicted ICDR")
        ax.set_ylabel("True ICDR")
        ax.set_title(f"{k}\nQWK={results[k]['grading']['qwk']:.3f}")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrices.png")
    plt.close(fig)

    # 2) ROC & PR curves for Referable DR
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    cohorts = [
        ("Internal Test", eval_df["split"] == "int_test"),
        ("Messidor-2", eval_df["dataset"] == "Messidor-2"),
        ("IDRiD", eval_df["dataset"] == "IDRiD"),
    ]
    for cname, cmask in cohorts:
        m = cmask.to_numpy() & (eval_df["gradable"].to_numpy() == 1) & (dec["status"] != "ungradable")
        yt = eval_df.loc[m, "y_rdr"].astype(int).to_numpy()
        ps = p_ref[m]
        if len(np.unique(yt)) == 2:
            fpr, tpr, _ = roc_curve(yt, ps)
            prec, rec, _ = precision_recall_curve(yt, ps)
            ax1.plot(fpr, tpr, lw=2, label=f"{cname} (AUC={roc_auc_score(yt, ps):.3f})")
            ax2.plot(rec, prec, lw=2, label=f"{cname} (AP={auc(rec, prec):.3f})")
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title("Referable DR ROC Curves")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.set_title("Referable DR Precision-Recall Curves")
    ax2.legend()
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_pr_curves.png")
    plt.close(fig)

    # 3) Reliability Diagram + Risk-Coverage Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for cname, cmask in cohorts:
        m = cmask.to_numpy() & (eval_df["gradable"].to_numpy() == 1) & (dec["status"] != "ungradable")
        yt = eval_df.loc[m, "y_rdr"].astype(int).to_numpy()
        ps = p_ref[m]
        bins = np.linspace(0, 1, 11)
        bx, by = [], []
        for i in range(10):
            bm = (ps >= bins[i]) & (ps < bins[i + 1] if i < 9 else ps <= 1.0)
            if bm.sum() >= 5:
                bx.append(ps[bm].mean())
                by.append(yt[bm].mean())
        ax1.plot(bx, by, "o-", lw=1.8, label=cname)

        # Risk-coverage curve (error = |decoded_grade - true_grade| >= 2 or wrong rDR, sorted by sigma_s)
        yg = eval_df.loc[m, "grade"].astype(int).to_numpy()
        err = (decode_grade(s_star[m]) != yg).astype(np.float64)
        order = np.argsort(sigma_s[m])
        err_sorted = err[order]
        cov = np.linspace(0.5, 1.0, 26)
        risks = [err_sorted[: max(1, int(c * len(err_sorted)))].mean() for c in cov]
        ax2.plot(cov * 100, np.array(risks) * 100, lw=1.8, label=f"{cname} (AURC={np.trapezoid(risks, cov):.3f})")

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax1.set_xlabel("Mean Predicted Referable Prob")
    ax1.set_ylabel("Empirical Referable Fraction")
    ax1.set_title("Reliability Diagram (Calibrated)")
    ax1.legend()
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Coverage (% Retained without Abstention)")
    ax2.set_ylabel("Grade Error Rate (%)")
    ax2.set_title("Risk-Coverage Curve (Selective Abstention)")
    ax2.legend()
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "reliability_risk_coverage.png")
    plt.close(fig)

    # 4) Synthetic Cataract Blur Stress Test
    if blur_summary is not None and len(blur_summary) > 0:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(blur_summary["sigma"], blur_summary["iqa_reject_pct"], "o-", lw=2, label="Gate 1 IQA Rejected (%)")
        ax.plot(blur_summary["sigma"], blur_summary["silent_fn_pct"], "s-", lw=2, label="Silent Miss of rDR ('No DR') (%)")
        ax.set_xlabel("Gaussian Blur Sigma (px @ 512)")
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Synthetic Cataract Blur Stress Test (500 Internal Test Images)")
        ax.legend()
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(fig_dir / "blur_stress_test.png")
        plt.close(fig)

    # 5) Grad-CAM showcase
    if gradcam_npz is not None and gradcam_npz.is_file():
        d = np.load(gradcam_npz, allow_pickle=True)
        if "seg_rgbs" in d:
            k = min(4, len(d["seg_rgbs"]))
            fig, axes = plt.subplots(k, 3, figsize=(8.5, 2.6 * k))
            if k == 1:
                axes = np.expand_dims(axes, 0)
            for i in range(k):
                rgb = d["seg_rgbs"][i]
                cam = d["seg_cams"][i].astype(np.float32)
                msk = d["seg_masks"][i]
                heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
                overlay = (0.55 * rgb + 0.45 * heat).astype(np.uint8)
                axes[i, 0].imshow(rgb)
                axes[i, 0].set_title(f"{d['seg_uids'][i]} (g={int(d['seg_grades'][i])})", fontsize=8)
                axes[i, 1].imshow(overlay)
                axes[i, 1].set_title("M2 Grad-CAM Overlay", fontsize=8)
                axes[i, 2].imshow(msk, cmap="hot")
                axes[i, 2].set_title("DDR Ground-Truth Lesion Mask", fontsize=8)
                for c in range(3):
                    axes[i, c].axis("off")
            plt.tight_layout()
            plt.savefig(fig_dir / "gradcam_showcase.png")
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, default=ROOT / "cache_512")
    parser.add_argument("--kaggle_dir", type=Path, default=ROOT / "outputs" / "kaggle")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()

    manifest = pd.read_parquet(args.cache_dir / "manifest.parquet")
    manifest["y_rdr"] = ((manifest["grade"].fillna(-1) >= 2) | (manifest["dme"].fillna(0) == 1)).astype(int)

    loaded = load_member_outputs(args.kaggle_dir)

    # Load IQA predictions (from k1)
    iqa_path = args.kaggle_dir / "k1" / "iqa_preds.parquet"
    iqa_df = pd.read_parquet(iqa_path)
    iqa_g2_path = args.kaggle_dir / "k1" / "iqa_gate_g2.json"
    iqa_g2 = json.load(open(iqa_g2_path)) if iqa_g2_path.is_file() else {}

    # Build eval DataFrame (C, int_test, ext_test)
    eval_df = manifest[manifest["split"].isin(["C", "int_test", "ext_test"])].copy().reset_index(drop=True)
    eval_df = eval_df.merge(iqa_df, on="image_uid", how="left").fillna(
        {"iqa_p_good": 1.0, "iqa_p_usable": 0.0, "iqa_p_reject": 0.0}
    )
    eval_uids = eval_df["image_uid"].to_numpy()
    c_mask = (eval_df["split"] == "C").to_numpy()
    c_grad_mask = c_mask & (eval_df["gradable"].to_numpy() == 1)

    # 1) Fit CORN temperature T_ord per model on Set C gradable images
    temps = {}
    c_y_int = eval_df.loc[c_grad_mask, "grade"].astype(int).to_numpy()
    c_uids_grad = eval_df.loc[c_grad_mask, "image_uid"].to_numpy()
    for mkey, item in loaded.items():
        c_logits8 = align_by_uid(c_uids_grad, item["eval_uids"], item["eval_logits8"])
        temps[mkey] = fit_temperature_corn(c_logits8, c_y_int)
        print(f"Temperature T_ord for {mkey}: {temps[mkey]:.4f}")

    # 2) Compute calibrated ensemble predictions on eval_df
    ens_eval = ensemble_predictions(eval_uids, loaded, temps, split_type="eval")

    # 3) Fit Stage C Stacker on Fold-0 OOF (using members that have OOF for Fold 0: m1_f0, m2_f0, m3_f0)
    f0_keys = {k: v for k, v in loaded.items() if k.endswith("_f0") and "oof_df" in v}
    stacker_active = False
    reg_models, cls_models, stacker_diag = [], [], {"passed": False, "reason": "no_f0_oof"}
    platt_lr = None

    if len(f0_keys) >= 1:
        oof_df = manifest[(manifest["split"] == "train") & (manifest["gradable"] == 1) & (manifest["fold"] == 0)].copy().reset_index(drop=True)
        oof_df = oof_df.merge(iqa_df, on="image_uid", how="left")
        oof_ens = ensemble_predictions(oof_df["image_uid"].to_numpy(), f0_keys, temps, split_type="oof")
        oof_df["s"] = oof_ens["s"]
        oof_df["p_gt0"] = oof_ens["cum_probs"][:, 0]
        oof_df["p_gt1"] = oof_ens["cum_probs"][:, 1]
        oof_df["p_gt2"] = oof_ens["cum_probs"][:, 2]
        oof_df["p_gt3"] = oof_ens["cum_probs"][:, 3]
        oof_df["sigma_s"] = oof_ens["sigma_s"]

        stacker_active, reg_models, cls_models, stacker_diag = fit_and_gate_stacker(oof_df)

    # Assemble features on eval_df
    eval_feat_df = eval_df.copy()
    eval_feat_df["s"] = ens_eval["s"]
    eval_feat_df["p_gt0"] = ens_eval["cum_probs"][:, 0]
    eval_feat_df["p_gt1"] = ens_eval["cum_probs"][:, 1]
    eval_feat_df["p_gt2"] = ens_eval["cum_probs"][:, 2]
    eval_feat_df["p_gt3"] = ens_eval["cum_probs"][:, 3]
    eval_feat_df["sigma_s"] = ens_eval["sigma_s"]

    if stacker_active:
        s_star, p_ref_raw = predict_stacker(eval_feat_df, reg_models, cls_models)
        platt_lr = fit_platt_scaler(p_ref_raw[c_grad_mask], eval_df.loc[c_grad_mask, "y_rdr"].to_numpy())
        p_ref = apply_platt_scaler(platt_lr, p_ref_raw)
    else:
        s_star = ens_eval["s"]
        p_ref = ens_eval["cum_probs"][:, 1]  # P_cal(y >= 2)
    p_vt = ens_eval["cum_probs"][:, 2]      # P_cal(y >= 3)

    # 4) Fit Gate 1 tau_q, domain-balanced Set C referral thresholds t_ref/t_vt, OOD Mahalanobis, and Gate 2 thresholds on Set C
    tau_q = choose_iqa_threshold(eval_df.loc[c_mask, "iqa_p_reject"].to_numpy(), eval_df.loc[c_mask, "gradable"].to_numpy(), max_gradable_rej_frac=0.02)
    c_ds_counts = eval_df.loc[c_grad_mask, "dataset"].value_counts()
    c_sw = eval_df.loc[c_grad_mask, "dataset"].map(lambda d: 1.0 / max(1, c_ds_counts[d])).to_numpy(dtype=np.float64)
    t_ref = choose_referral_threshold(p_ref[c_grad_mask], eval_df.loc[c_grad_mask, "y_rdr"].to_numpy(), min_sens=0.93, min_wilson_lb=0.88, sample_weights=c_sw)
    c_yv = (eval_df.loc[c_grad_mask, "grade"].astype(int).to_numpy() >= 3).astype(int)
    t_vt = choose_referral_threshold(p_vt[c_grad_mask], c_yv, min_sens=0.95, min_wilson_lb=0.80)

    # Mahalanobis OOD + M1 Linear Probe
    ood_scores = np.zeros(len(eval_df), dtype=np.float32)
    ood_thr = 1.0
    ood_model = None
    probe_acc = float("nan")
    embs_path = args.kaggle_dir / "k3" / "m1_dinov3_f0_embs.npz"
    if embs_path.is_file():
        ed = np.load(embs_path, allow_pickle=True)
        ood_model = MahalanobisOOD().fit(ed["train_embs"], ed["train_grades"])
        eval_embs_aligned = align_by_uid(eval_uids, ed["eval_uids"], ed["eval_embs"])
        ood_scores = ood_model.score(eval_embs_aligned)
        ood_thr = float(np.quantile(ood_scores[c_grad_mask], 0.99))

        # Linear probe predicting dataset identity from M1 embeddings (Part J.5 shortcut audit)
        lp = LogisticRegression(max_iter=500, C=1.0)
        lp.fit(ed["train_embs"].astype(np.float32), ed["train_datasets"])
        int_m = (eval_df["split"] == "int_test").to_numpy()
        probe_acc = float(accuracy_score(eval_df.loc[int_m, "dataset"], lp.predict(eval_embs_aligned[int_m].astype(np.float32))))
        print(f"M1 Embedding Linear Probe (dataset predictability on int_test): acc={probe_acc:.4f}")

    # Gate 2 abstention budget calibration (<= 10% on Set C gradable)
    ens_t = fit_ensemble_temperature(ens_eval["class_probs"][c_grad_mask], c_y_int)
    ens_cls_cal = apply_temperature_probs(ens_eval["class_probs"], ens_t)
    print(f"Post-ensemble Temperature T_ens (Set C): {ens_t:.4f}")
    c_cls_probs = ens_cls_cal[c_grad_mask]
    c_sigma = ens_eval["sigma_s"][c_grad_mask]
    c_abs_rate = 1.0
    aps_q_hat = 0.90
    sigma_thr = float(np.quantile(c_sigma, 0.95))
    for alpha, sig_q in ((0.10, 0.90), (0.15, 0.93), (0.20, 0.95), (0.25, 0.96), (0.30, 0.97), (0.35, 0.98)):
        aps_q_hat = fit_conformal_aps_quantile(c_cls_probs, c_y_int, alpha=alpha)
        sigma_thr = float(np.quantile(c_sigma, sig_q))
        dec_c = apply_decision_rules(
            s_star[c_grad_mask], p_ref[c_grad_mask], p_vt[c_grad_mask], c_cls_probs,
            c_sigma, ood_scores[c_grad_mask], ens_eval["member_p_gt2"][c_grad_mask],
            eval_df.loc[c_grad_mask, "iqa_p_reject"].to_numpy(),
            tau_q, t_ref, t_vt, aps_q_hat, sigma_thr, ood_thr,
        )
        c_abs_rate = float((dec_c["status"] == "abstain").mean())
        print(f"Abstention budget check (alpha={alpha}, sig_q={sig_q}): Set C abstain={c_abs_rate*100:.2f}%")
        if c_abs_rate <= 0.10:
            break
    if c_abs_rate > 0.10:
        for q_try in np.linspace(aps_q_hat, 0.50, 12):
            dec_c = apply_decision_rules(
                s_star[c_grad_mask], p_ref[c_grad_mask], p_vt[c_grad_mask], c_cls_probs,
                c_sigma, ood_scores[c_grad_mask], ens_eval["member_p_gt2"][c_grad_mask],
                eval_df.loc[c_grad_mask, "iqa_p_reject"].to_numpy(),
                tau_q, t_ref, t_vt, float(q_try), sigma_thr, ood_thr,
            )
            r_try = float((dec_c["status"] == "abstain").mean())
            aps_q_hat = float(q_try)
            c_abs_rate = r_try
            if r_try <= 0.10:
                break
        print(f"Adjusted APS q_hat={aps_q_hat:.4f} to meet Part J.4 budget: Set C abstain={c_abs_rate*100:.2f}%")

    # Apply frozen decisions across all eval_df
    dec = apply_decision_rules(
        s_star, p_ref, p_vt, ens_cls_cal, ens_eval["sigma_s"], ood_scores,
        ens_eval["member_p_gt2"], eval_df["iqa_p_reject"].to_numpy(),
        tau_q, t_ref, t_vt, aps_q_hat, sigma_thr, ood_thr,
    )

    # Save calibration.json & artifacts
    cal_payload = {
        "model_version": "dr-v2.0.0-demo",
        "models_loaded": sorted(loaded.keys()),
        "temperatures_ord": temps,
        "ens_temperature": ens_t,
        "stacker_active": stacker_active,
        "stacker_diag": stacker_diag,
        "tau_q": tau_q,
        "t_ref": t_ref,
        "t_vt": t_vt,
        "aps_q_hat": aps_q_hat,
        "sigma_thr": sigma_thr,
        "ood_thr": ood_thr,
    }
    cal_bytes = json.dumps(cal_payload, sort_keys=True, indent=2).encode("utf-8")
    cal_payload["calibration_hash"] = "sha256:" + hashlib.sha256(cal_bytes).hexdigest()
    with open(args.out_dir / "calibration.json", "w") as f:
        json.dump(cal_payload, f, indent=2)
    with open(args.out_dir / "models" / "cal_artifacts.pkl", "wb") as f:
        pickle.dump({"reg_models": reg_models, "cls_models": cls_models, "platt_lr": platt_lr, "ood_model": ood_model}, f)

    # 5) Evaluate cohorts
    results = {}
    cohort_masks = [
        ("C", eval_df["split"] == "C"),
        ("int_test", eval_df["split"] == "int_test"),
        ("int_EyePACS", (eval_df["split"] == "int_test") & (eval_df["dataset"] == "EyePACS")),
        ("int_DDR", (eval_df["split"] == "int_test") & (eval_df["dataset"] == "DDR")),
        ("int_APTOS", (eval_df["split"] == "int_test") & (eval_df["dataset"] == "APTOS")),
        ("int_DeepDRiD", (eval_df["split"] == "int_test") & (eval_df["dataset"] == "DeepDRiD")),
        ("Messidor-2", eval_df["dataset"] == "Messidor-2"),
        ("IDRiD", eval_df["dataset"] == "IDRiD"),
    ]
    for name, mask in cohort_masks:
        m = mask.to_numpy()
        if not m.any():
            continue
        sub_dec = {k: (v[m] if isinstance(v, np.ndarray) else [v[i] for i in np.where(m)[0]]) for k, v in dec.items()}
        results[name] = evaluate_subset(
            name, eval_df[m].reset_index(drop=True), sub_dec,
            p_ref[m], p_vt[m], s_star[m], t_ref, t_vt, rdr_col="y_rdr", n_boot=args.n_boot
        )
        # Also grade >= 2 only for Messidor-2 & IDRiD (since DME is surrogate on fundus)
        if name in ("Messidor-2", "IDRiD"):
            df_g2 = eval_df[m].copy().reset_index(drop=True)
            df_g2["y_rdr_nodme"] = (df_g2["grade"].fillna(-1) >= 2).astype(int)
            results[f"{name}_noDME"] = evaluate_subset(
                f"{name}_noDME", df_g2, sub_dec,
                p_ref[m], p_vt[m], s_star[m], t_ref, t_vt, rdr_col="y_rdr_nodme", n_boot=500
            )

    # 6) Messidor-2 2-half Recalibration Simulation (Part J.5)
    m2_m = ((eval_df["dataset"] == "Messidor-2") & (eval_df["gradable"] == 1)).to_numpy()
    m2_df = eval_df[m2_m].copy().reset_index(drop=True)
    m2_pids = sorted(m2_df["patient_id"].unique())
    half1_pids = set(m2_pids[::2])
    h1 = m2_df["patient_id"].isin(half1_pids).to_numpy()
    h2 = ~h1
    recal_metrics = []
    for fit_m, test_m in ((h1, h2), (h2, h1)):
        t_local = choose_referral_threshold(p_ref[m2_m][fit_m], m2_df.loc[fit_m, "y_rdr"].to_numpy(), min_sens=0.90, min_wilson_lb=0.82)
        recal_metrics.append(binary_metrics_at_threshold(m2_df.loc[test_m, "y_rdr"].to_numpy(), p_ref[m2_m][test_m], t_local))
    m2_recal = {
        "sens": float(np.mean([r["sens"] for r in recal_metrics])),
        "spec": float(np.mean([r["spec"] for r in recal_metrics])),
        "auroc": float(np.mean([r["auroc"] for r in recal_metrics])),
    }

    # 7) Synthetic Cataract Blur Stress Test summary
    blur_iqa_p = args.kaggle_dir / "k1" / "iqa_blur.parquet"
    blur_m2_p = args.kaggle_dir / "k1" / "m2_convnext_f0_blur.parquet"
    blur_summary = None
    if blur_iqa_p.is_file() and blur_m2_p.is_file():
        bi = pd.read_parquet(blur_iqa_p)
        bm = pd.read_parquet(blur_m2_p)
        bm = bm.merge(bi, on=["image_uid", "blur_sigma"]).merge(eval_df[["image_uid", "grade", "y_rdr"]].drop_duplicates(), on="image_uid")
        rows = []
        for sig, sub in bm.groupby("blur_sigma"):
            rej = sub["iqa_p_reject"] >= tau_q
            pos = sub["y_rdr"] == 1
            # Silent false negative: NOT rejected by IQA AND predicted grade == 0 on true referable DR
            silent_fn = pos & (~rej) & (sub["score_raw"] < 0.5)
            rows.append(
                {
                    "sigma": float(sig),
                    "n": int(len(sub)),
                    "iqa_reject_pct": float(rej.mean() * 100),
                    "silent_fn_pct": float(silent_fn[pos].mean() * 100) if pos.any() else 0.0,
                    "mean_score_on_rdr": float(sub.loc[pos, "score_raw"].mean()) if pos.any() else 0.0,
                }
            )
        blur_summary = pd.DataFrame(rows)

    gradcam_json_p = args.kaggle_dir / "k1" / "gradcam_audit.json"
    gradcam_summary = json.load(open(gradcam_json_p)) if gradcam_json_p.is_file() else {}
    gradcam_npz = args.kaggle_dir / "k1" / "gradcam_examples.npz"

    make_plots(
        args.out_dir / "reports" / "figures",
        results, eval_df, p_ref, dec, ens_eval["sigma_s"], s_star, blur_summary, gradcam_npz
    )

    # Save full JSON + Markdown report
    full_summary = {
        "calibration": cal_payload,
        "iqa_gate_g2": iqa_g2,
        "m1_linear_probe_acc": probe_acc,
        "messidor2_recalibration_sim": m2_recal,
        "blur_stress_test": blur_summary.to_dict("records") if blur_summary is not None else [],
        "gradcam_audit": gradcam_summary,
        "cohorts": results,
    }
    with open(args.out_dir / "reports" / "metrics_summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)

    lines = [
        "# ARGUS Diabetic Retinopathy Grading — Demo Benchmark Report",
        "",
        f"**Model Version:** `{cal_payload['model_version']}` | **Members Loaded:** {', '.join(sorted(loaded.keys()))}",
        f"**Calibration Hash:** `{cal_payload['calibration_hash']}`",
        f"**Thresholds (fitted on Set C):** `tau_q={tau_q:.4f}`, `t_ref={t_ref:.4f}`, `t_vt={t_vt:.4f}`, `sigma_thr={sigma_thr:.4f}`, `ood_thr={ood_thr:.4f}`, Stacker Active: `{stacker_active}`",
        "",
        "## Gate 1 — IQA (Unseen EyeQ)",
        f"- Accuracy: **{iqa_g2.get('eyeq_acc', 0):.4f}** (Gate >= 0.85) | Reject Recall: **{iqa_g2.get('eyeq_reject_recall', 0):.4f}** (Gate >= 0.85)",
        "",
        "## Main Cohort Benchmarks (Frozen Thresholds)",
        "| Cohort | N | QWK (95% CI) | rDR AUROC (95% CI) | Sens @ t_ref | Spec @ t_ref | ECE | Abstain % | G4 Auto-Clear |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cname in ("int_test", "int_EyePACS", "int_DDR", "int_APTOS", "int_DeepDRiD", "Messidor-2", "Messidor-2_noDME", "IDRiD", "IDRiD_noDME"):
        if cname not in results:
            continue
        r = results[cname]
        qb = r["bootstrap"]["qwk"]
        ab = r["bootstrap"]["rdr_auroc"]
        lines.append(
            f"| {cname} | {r['n_eval_a']} | {r['grading']['qwk']:.3f} ({qb[1]:.3f}–{qb[2]:.3f}) | "
            f"{r['rdr']['auroc']:.3f} ({ab[1]:.3f}–{ab[2]:.3f}) | {r['rdr']['sens']:.3f} | {r['rdr']['spec']:.3f} | "
            f"{r['rdr']['ece']:.3f} | {r['abstain_rate']*100:.1f}% | {r['g4_autocleared_count']}/{r['g4_total']} |"
        )
    lines.extend([
        "",
        "## Additional Safety & Shortcut Audits",
        f"- **Messidor-2 2-Half Site Recalibration Sim:** AUROC={m2_recal['auroc']:.3f}, Sens={m2_recal['sens']:.3f}, Spec={m2_recal['spec']:.3f}",
        f"- **M1 Embedding Linear Probe (dataset identity on int_test):** Accuracy = {probe_acc:.4f}",
        f"- **Grad-CAM DDR Lesion Energy:** {gradcam_summary.get('mean_lesion_energy_ratio', 0):.4f} vs random baseline {gradcam_summary.get('mean_random_mask_baseline', 0):.4f} ({gradcam_summary.get('lesion_enrichment_x', 0):.2f}x enrichment)",
        f"- **DDR Lesion Occlusion Test (n={gradcam_summary.get('occlusion_n', 0)}):** lesion fill score drop = {gradcam_summary.get('occlusion_mean_drop_lesion', 0):+.4f} vs control mask drop = {gradcam_summary.get('occlusion_mean_drop_random', 0):+.4f}",
    ])
    if blur_summary is not None:
        lines.append("- **Synthetic Cataract Blur Stress Test:**")
        for _, br in blur_summary.iterrows():
            lines.append(f"  - `sigma={br['sigma']}`: IQA Rejected = {br['iqa_reject_pct']:.1f}%, Silent rDR Miss = {br['silent_fn_pct']:.1f}%")

    (args.out_dir / "reports" / "demo_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Report and figures generated in", args.out_dir / "reports")


if __name__ == "__main__":
    main()
