"""FastAPI Live Demo Server & Web UI backend for ARGUS DR Grading."""
from __future__ import annotations

import base64
import io
import json
import os
import pickle
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = ROOT.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dr.data.augment import apply_ben_graham, make_fov_mask
from dr.data.preprocess import fov_crop_square
from dr.data.shard_dataset import apply_dihedral_view
from dr.eval.gradcam_audit import compute_convnext_gradcam
from dr.eval.metrics import decode_grade
from dr.infer.calibrate import (
    apply_platt_scaler,
    apply_temperature_probs,
    calibrated_corn_from_logits8,
    predict_conformal_aps_sets,
)
from dr.infer.stacker import STACKER_FEATURE_COLS
from dr.models.backbones import DRGraderModel, IQAModel

MODELS_DIR = Path(os.environ.get("ARGUS_MODELS_DIR", ROOT / "outputs" / "models"))
CALIBRATION_PATH = Path(os.environ.get("ARGUS_CALIBRATION_PATH", ROOT / "outputs" / "calibration.json"))
REPORTS_DIR = Path(os.environ.get("ARGUS_REPORTS_DIR", ROOT / "outputs" / "reports"))
STATIC_DIR = Path(__file__).resolve().parent / "static"
WEB_DIST_DIR = REPO_ROOT / "web" / "dist"

REQUIRED_MODEL_FILES = [
    "iqa_ema.pt",
    "cal_artifacts.pkl",
    "m1_dinov3_f0_ema.pt",
    "m2_convnext_f0_ema.pt",
    "m2_convnext_f1_ema.pt",
    "m3_effnet_f0_ema.pt",
    "m3_effnet_f1_ema.pt",
]

STATE: dict[str, Any] = {
    "loaded": False,
    "loading": False,
    "status_msg": "Initializing...",
    "error": None,
    "missing_models": [],
    "progress_loaded": 0,
    "progress_total": 0,
}
LOAD_LOCK = threading.Lock()


def _check_missing_models() -> list[str]:
    return [fname for fname in REQUIRED_MODEL_FILES if not (MODELS_DIR / fname).is_file()]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["samples"] = _discover_samples()
    t = threading.Thread(target=load_runtime, daemon=True)
    t.start()
    yield


app = FastAPI(title="ARGUS-Scan Local Clinical Inference", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)


def _to_tensor(rgb: np.ndarray, mask: np.ndarray, r_frac: float, mean, std, graham: bool) -> torch.Tensor:
    proc = apply_ben_graham(rgb, mask, r_frac) if graham else np.where(mask[..., None] > 0, rgb, 0)
    arr = proc.transpose(2, 0, 1).astype(np.float32) / 255.0
    arr = (arr - np.array(mean, dtype=np.float32).reshape(3, 1, 1)) / np.array(std, dtype=np.float32).reshape(3, 1, 1)
    return torch.from_numpy(arr)


def _encode_png_b64(rgb: np.ndarray, max_dim: int = 448) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        sc = max_dim / max(h, w)
        rgb = cv2.resize(rgb, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _discover_samples() -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    m2_dir = REPO_ROOT / "data" / "external" / "Messidor-2"
    m2_csv = m2_dir / "messidor_data.csv"
    m2_imgs = m2_dir / "IMAGES"
    if m2_csv.is_file() and m2_imgs.is_dir():
        disk_map = {p.name.lower(): p for p in m2_imgs.iterdir() if p.is_file()}
        df = pd.read_csv(m2_csv)
        df = df[df["adjudicated_gradable"] == 1]
        for g in (0, 1, 2, 3, 4):
            sub = df[df["adjudicated_dr_grade"] == g]
            for _, r in sub.iterrows():
                p = disk_map.get(str(r["image_id"]).strip().lower())
                if p and p.is_file():
                    dme = int(r["adjudicated_dme"]) if not pd.isna(r["adjudicated_dme"]) else 0
                    samples.append(
                        {
                            "id": f"m2_g{g}",
                            "label": f"Messidor-2 Grade {g}" + (" (+DME)" if dme else ""),
                            "dataset": "Messidor-2 (External)",
                            "true_grade": g,
                            "true_quality": "Gradable",
                            "path": str(p),
                        }
                    )
                    break

    eq_csv = REPO_ROOT / "data" / "raw" / "EyeQ" / "data" / "Label_EyeQ_test.csv"
    ep_test = REPO_ROOT / "data" / "raw" / "EyePACS" / "test"
    if eq_csv.is_file() and ep_test.is_dir():
        eq = pd.read_csv(eq_csv)
        rej = eq[eq["quality"] == 2]
        for _, r in rej.head(20).iterrows():
            stem = str(r["image"]).rsplit(".", 1)[0]
            p = ep_test / f"{stem}.jpeg"
            if p.is_file():
                samples.append(
                    {
                        "id": "eyeq_reject",
                        "label": "EyeQ Reject (Ungradable Blur/Artifact)",
                        "dataset": "EyeQ Test",
                        "true_grade": None,
                        "true_quality": "Reject",
                        "path": str(p),
                    }
                )
                break
    return samples


def load_runtime() -> None:
    if STATE.get("loaded"):
        return
    with LOAD_LOCK:
        if STATE.get("loaded"):
            return
        STATE["loading"] = True
        STATE["error"] = None
        STATE["missing_models"] = []
        STATE["progress_loaded"] = 0
        STATE["status_msg"] = "Checking calibration & model checkpoints..."
        try:
            missing = _check_missing_models()
            if not CALIBRATION_PATH.is_file():
                missing = ["calibration.json", *missing]
            if missing:
                STATE["missing_models"] = missing
                STATE["error"] = (
                    "Required model checkpoints are missing ("
                    + ", ".join(missing)
                    + "). Run setup.bat to download and verify model weights."
                )
                STATE["status_msg"] = "Model checkpoints missing"
                STATE["loading"] = False
                STATE["loaded"] = False
                return

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            STATE["device_name"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
            cal = json.load(open(CALIBRATION_PATH, "r"))
            art_p = MODELS_DIR / "cal_artifacts.pkl"
            art = pickle.load(open(art_p, "rb")) if art_p.is_file() else None

            ckpt_map = {
                "m1_dinov3_f0": MODELS_DIR / "m1_dinov3_f0_ema.pt",
                "m2_convnext_f0": MODELS_DIR / "m2_convnext_f0_ema.pt",
                "m2_convnext_f1": MODELS_DIR / "m2_convnext_f1_ema.pt",
                "m3_effnet_f0": MODELS_DIR / "m3_effnet_f0_ema.pt",
                "m3_effnet_f1": MODELS_DIR / "m3_effnet_f1_ema.pt",
            }
            present = [(k, p) for k, p in ckpt_map.items() if p.is_file()]
            STATE["progress_total"] = len(present) + 1

            STATE["status_msg"] = "Loading Gate 1 image quality model..."
            iqa_ck = torch.load(MODELS_DIR / "iqa_ema.pt", map_location="cpu", weights_only=False)
            iqa = IQAModel(pretrained=False)
            iqa.load_state_dict(iqa_ck["model"])
            iqa = iqa.to(device).eval()
            STATE["progress_loaded"] = 1

            models: dict[str, dict[str, Any]] = {}
            for idx, (mkey, ck_p) in enumerate(present, 1):
                STATE["status_msg"] = f"Loading model {idx}/{len(present)}: {mkey}..."
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                m = DRGraderModel(ck["member_key"], pretrained=False, override_model_name=ck["model_name"])
                m.load_state_dict(ck["model"])
                m = m.to(device).eval()
                models[mkey] = {
                    "model": m,
                    "member_key": ck["member_key"],
                    "model_name": ck["model_name"],
                    "img_size": int(ck["img_size"]),
                    "mean": ck["mean"],
                    "std": ck["std"],
                }
                STATE["progress_loaded"] = 1 + idx
                print(f"[ARGUS UI] Loaded {mkey} on {device}", flush=True)

            samples = STATE.get("samples") or _discover_samples()
            STATE.update(
                {
                    "loaded": True,
                    "loading": False,
                    "error": None,
                    "missing_models": [],
                    "status_msg": "Ready",
                    "device": device,
                    "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                    "cal": cal,
                    "art": art,
                    "iqa": iqa,
                    "iqa_mean": iqa_ck["mean"],
                    "iqa_std": iqa_ck["std"],
                    "models": models,
                    "samples": samples,
                }
            )
        except Exception as exc:
            STATE["loaded"] = False
            STATE["loading"] = False
            STATE["error"] = f"Failed to initialize inference engine: {exc}"
            STATE["status_msg"] = "Initialization error"
            print(f"[ARGUS UI] Error loading runtime: {exc}", flush=True)


def _serve_spa_or_legacy(rel_path: str = "") -> FileResponse:
    dist_index = WEB_DIST_DIR / "index.html"
    if dist_index.is_file():
        if rel_path:
            dist_root = WEB_DIST_DIR.resolve()
            candidate = (WEB_DIST_DIR / rel_path).resolve()
            try:
                candidate.relative_to(dist_root)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail="Not found") from exc
            if candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(dist_index)
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return _serve_spa_or_legacy()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "mode": "local",
        "ready": bool(STATE.get("loaded")),
        "loading": bool(STATE.get("loading")),
        "status_msg": STATE.get("status_msg", "Initializing..."),
        "progress": {
            "loaded": int(STATE.get("progress_loaded", 0)),
            "total": int(STATE.get("progress_total", 0)),
        },
        "device": STATE.get("device_name", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"),
        "models_loaded": sorted(STATE.get("models", {}).keys()),
        "missing_models": STATE.get("missing_models", []),
        "error": STATE.get("error"),
        "model_version": STATE.get("cal", {}).get("model_version", "dr-v1.0.0"),
        "calibration_hash": STATE.get("cal", {}).get("calibration_hash", ""),
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    ready = bool(STATE.get("loaded"))
    samples = STATE.get("samples") or _discover_samples()
    return {
        "ready": ready,
        "status_msg": STATE.get("status_msg", "Loading..."),
        "device": STATE.get("device_name", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"),
        "models_loaded": sorted(STATE.get("models", {}).keys()),
        "model_version": STATE.get("cal", {}).get("model_version", "dr-demo"),
        "samples": [{k: v for k, v in s.items() if k != "path"} for s in samples],
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    summary_p = REPORTS_DIR / "metrics_summary.json"
    summary = json.load(open(summary_p, "r")) if summary_p.is_file() else {}
    fig_dir = REPORTS_DIR / "figures"
    figs = sorted(p.name for p in fig_dir.glob("*.png")) if fig_dir.is_dir() else []
    cal = STATE.get("cal") or (json.load(open(CALIBRATION_PATH, "r")) if CALIBRATION_PATH.is_file() else {})
    return {"summary": summary, "figures": figs, "calibration": cal}


@app.get("/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    p = REPORTS_DIR / "figures" / safe_name
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(p)


@app.post("/api/predict")
def predict_endpoint(
    file: UploadFile | None = File(None),
    sample_id: str | None = Form(None),
    tta_views: int = Form(8),
) -> dict[str, Any]:
    if not STATE.get("loaded"):
        load_runtime()
    if STATE.get("error") or not STATE.get("loaded"):
        raise HTTPException(
            status_code=503,
            detail=STATE.get("error") or "Inference engine is not ready. Run setup.bat to install model checkpoints.",
        )
    t0 = time.time()
    tta_v = 8 if int(tta_views) >= 8 else 1
    truth_meta = None

    if sample_id:
        match = next((s for s in STATE["samples"] if s["id"] == sample_id), None)
        if not match:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
        img_uid = Path(match["path"]).stem
        try:
            pil = ImageOps.exif_transpose(Image.open(match["path"])).convert("RGB")
            rgb_raw = np.array(pil)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to read sample image: {exc}") from exc
        truth_meta = {"label": match["label"], "true_grade": match["true_grade"], "true_quality": match["true_quality"]}
    elif file is not None:
        raw_bytes = file.file.read()
        img_uid = Path(file.filename or "upload.png").stem
        try:
            pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
            rgb_raw = np.array(pil)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="Unsupported or unreadable image file. Upload a valid PNG, JPEG, or TIFF color fundus photograph.",
            ) from exc
    else:
        raise HTTPException(status_code=400, detail="Provide either file or sample_id")

    raw_b64 = _encode_png_b64(rgb_raw)
    try:
        cropped, r_frac, _ = fov_crop_square(rgb_raw, thr=10, out=512)
    except Exception:
        return {
            "decision": {
                "image_uid": img_uid,
                "status": "ungradable",
                "ungradable_reason": "no_fov",
                "triage": "recapture",
                "model_version": STATE["cal"]["model_version"],
                "calibration_hash": STATE["cal"]["calibration_hash"],
            },
            "visuals": {"raw_b64": raw_b64},
            "per_model": {},
            "meta": {"device": STATE["device_name"], "latency_ms": round((time.time() - t0) * 1000, 1), "truth": truth_meta},
        }

    mask512 = make_fov_mask(512, r_frac)
    fov_b64 = _encode_png_b64(np.where(mask512[..., None] > 0, cropped, 0))
    graham_rgb = apply_ben_graham(cropped, mask512, r_frac)
    graham_b64 = _encode_png_b64(graham_rgb)

    device: torch.device = STATE["device"]
    cal = STATE["cal"]
    art = STATE["art"]

    with torch.no_grad():
        x_iqa = _to_tensor(cropped, mask512, r_frac, STATE["iqa_mean"], STATE["iqa_std"], graham=False).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            p_iqa = torch.softmax(STATE["iqa"](x_iqa).float(), dim=-1)[0].cpu().numpy()

    q_dict = {"good": float(p_iqa[0]), "usable": float(p_iqa[1]), "reject": float(p_iqa[2])}
    if float(p_iqa[2]) >= cal["tau_q"]:
        return {
            "decision": {
                "image_uid": img_uid,
                "status": "ungradable",
                "ungradable_reason": "quality",
                "quality": q_dict,
                "triage": "recapture",
                "model_version": cal["model_version"],
                "calibration_hash": cal["calibration_hash"],
            },
            "visuals": {"raw_b64": raw_b64, "fov_b64": fov_b64, "graham_b64": graham_b64},
            "per_model": {},
            "meta": {"device": STATE["device_name"], "latency_ms": round((time.time() - t0) * 1000, 1), "tta_views": tta_v, "truth": truth_meta},
        }

    per_s, per_cum, per_cls, per_model_info = {}, {}, {}, {}
    m1_emb = None
    cam_m2_entry = None

    with torch.no_grad():
        for mkey, entry in STATE["models"].items():
            img_sz = entry["img_size"]
            m = entry["model"]
            base_rgb = cv2.resize(cropped, (img_sz, img_sz), interpolation=cv2.INTER_AREA)
            base_m = make_fov_mask(img_sz, r_frac)
            views = torch.stack(
                [
                    _to_tensor(apply_dihedral_view(base_rgb, v), apply_dihedral_view(base_m, v), r_frac, entry["mean"], entry["std"], graham=(entry["member_key"] == "m3_effnet"))
                    for v in range(tta_v)
                ],
                dim=0,
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = m(views, return_feat=(mkey.startswith("m1_")))
            s_hat = float(out["s_hat"].float().mean().item())
            z8 = out["ord_logits"].float().cpu().numpy()[None, :, :]
            t_ord = cal["temperatures_ord"].get(mkey, 1.0)
            cum, cls_p, ey = calibrated_corn_from_logits8(z8, t_ord)
            s_m = 0.5 * s_hat + 0.5 * float(ey[0])
            per_s[mkey] = s_m
            per_cum[mkey] = cum[0]
            per_cls[mkey] = cls_p[0]
            per_model_info[mkey] = {
                "score": round(s_m, 3),
                "grade": int(decode_grade(np.array([s_m]))[0]),
                "p_referable": round(float(cum[0][1]), 4),
                "grade_probs": [round(float(x), 4) for x in cls_p[0]],
            }
            if mkey.startswith("m1_"):
                m1_emb = out["feat"].float().mean(dim=0, keepdim=True).cpu().numpy()
            if entry["member_key"] == "m2_convnext" and cam_m2_entry is None:
                cam_m2_entry = entry

    fams = {"m1": [], "m2": [], "m3": []}
    for k in per_s:
        fams[k[:2]].append(k)
    fam_s = [np.mean([per_s[k] for k in ks]) for ks in fams.values() if ks]
    fam_cum = [np.mean([per_cum[k] for k in ks], axis=0) for ks in fams.values() if ks]
    fam_cls = [np.mean([per_cls[k] for k in ks], axis=0) for ks in fams.values() if ks]

    s_ens = float(np.mean(fam_s))
    cum_ens = np.mean(fam_cum, axis=0)
    cls_ens = np.mean(fam_cls, axis=0)
    cls_ens /= np.clip(cls_ens.sum(), 1e-8, None)
    sigma_s = float(np.std(list(per_s.values())))

    p_ref = float(cum_ens[1])
    p_vt = float(cum_ens[2])
    grade = int(decode_grade(np.array([s_ens]))[0])

    if cal.get("stacker_active") and art is not None and art.get("reg_models"):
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
        s_ens = float(np.mean([rm.predict(row_x)[0] for rm in art["reg_models"]]))
        p_ref_raw = float(np.mean([cm.predict_proba(row_x)[0, 1] for cm in art["cls_models"]]))
        p_ref = float(apply_platt_scaler(art["platt_lr"], np.array([p_ref_raw]))[0]) if art.get("platt_lr") is not None else p_ref_raw
        grade = int(decode_grade(np.array([s_ens]))[0])

    referable = p_ref >= cal["t_ref"]
    vtdr = p_vt >= cal["t_vt"]
    grade_flagged = bool(referable and grade <= 1)

    ood_score = float(art["ood_model"].score(m1_emb)[0]) if (art is not None and m1_emb is not None and art.get("ood_model") is not None) else 0.0
    cls_cal = apply_temperature_probs(cls_ens[None, :], cal.get("ens_temperature", 1.0))[0]
    cset = predict_conformal_aps_sets(cls_cal[None, :], cal["aps_q_hat"])[0]
    straddles = any(c <= 1 for c in cset) and any(c >= 2 for c in cset)
    sev_guard = any(per_cum[k][2] >= 0.5 for k in per_cum) and grade <= 1
    inconsistent_neg = (not referable) and grade >= 2

    reasons = []
    if straddles:
        reasons.append("conformal_boundary")
    if sigma_s > cal["sigma_thr"]:
        reasons.append("ensemble_disagreement")
    if ood_score > cal["ood_thr"]:
        reasons.append("ood")
    if sev_guard:
        reasons.append("severe_error_guard")
    if inconsistent_neg:
        reasons.append("inconsistent_low_pref_high_grade")

    abstain = bool(reasons)
    status = "abstain" if abstain else "graded"
    triage = "human_grader" if abstain else ("urgent_refer" if vtdr else ("refer" if referable else "rescreen_12m"))

    gradcam_b64 = ""
    if cam_m2_entry is not None:
        x_cam = _to_tensor(cropped, mask512, r_frac, cam_m2_entry["mean"], cam_m2_entry["std"], graham=False).unsqueeze(0).to(device)
        cam = compute_convnext_gradcam(cam_m2_entry["model"], x_cam)[0]
        cam_512 = cv2.resize(cam, (512, 512), interpolation=cv2.INTER_LINEAR)
        heat = cv2.applyColorMap((np.clip(cam_512, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
        overlay = (0.55 * cropped + 0.45 * heat).astype(np.uint8)
        overlay[mask512 == 0] = 0
        gradcam_b64 = _encode_png_b64(overlay)

    return {
        "decision": {
            "image_uid": img_uid,
            "status": status,
            "ungradable_reason": None,
            "quality": q_dict,
            "grade": grade,
            "grade_flagged": grade_flagged,
            "grade_probs": [round(float(x), 4) for x in cls_cal],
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
        },
        "abstain_reasons": reasons,
        "continuous_score": round(s_ens, 3),
        "per_model": per_model_info,
        "visuals": {"raw_b64": raw_b64, "fov_b64": fov_b64, "graham_b64": graham_b64, "gradcam_b64": gradcam_b64},
        "meta": {"device": STATE["device_name"], "latency_ms": round((time.time() - t0) * 1000, 1), "tta_views": tta_v, "truth": truth_meta},
    }


@app.get("/{full_path:path}", response_class=HTMLResponse)
def spa_fallback(full_path: str) -> FileResponse:
    if full_path.startswith("api/") or full_path == "api" or full_path.startswith("figures/") or full_path == "figures":
        raise HTTPException(status_code=404, detail="Not found")
    return _serve_spa_or_legacy(full_path)


def main() -> None:
    import uvicorn
    port = int(os.environ.get("ARGUS_PORT", 8000))
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
