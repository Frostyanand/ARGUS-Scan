"""Dataset ingestion and label harmonisation (Part C.2 & C.3)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

EYEQ_MAP = {0: "Good", 1: "Usable", 2: "Reject"}


def _check_exists(paths: Iterable[str], dataset: str) -> None:
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{dataset}: {len(missing)} missing files, first={missing[:5]}")


def ingest_eyepacs_and_eyeq(data_root: Path) -> pd.DataFrame:
    ep_dir = data_root / "raw" / "EyePACS"
    eq_dir = data_root / "raw" / "EyeQ" / "data"

    eq_train = pd.read_csv(eq_dir / "Label_EyeQ_train.csv")
    eq_test = pd.read_csv(eq_dir / "Label_EyeQ_test.csv")
    eq_map: dict[str, int] = {}
    for df in (eq_train, eq_test):
        for img_name, q in zip(df["image"].astype(str), df["quality"].astype(int)):
            stem = img_name.rsplit(".", 1)[0]
            eq_map[stem] = int(q)

    rows = []
    # Train split (35,126)
    tr_df = pd.read_csv(ep_dir / "trainLabels.csv")
    for img, level in zip(tr_df["image"].astype(str), tr_df["level"].astype(int)):
        pid, side = img.split("_", 1)
        q_code = eq_map.get(img, None)
        q_label = EYEQ_MAP[q_code] if q_code is not None else "NA"
        gradable = 0 if q_label == "Reject" else 1
        rows.append(
            {
                "image_uid": f"eyepacs_{img}",
                "dataset": "EyePACS",
                "orig_path": str(ep_dir / "train" / f"{img}.jpeg"),
                "patient_id": f"eyepacs:{pid}",
                "eye": "L" if side.lower().startswith("l") else "R",
                "grade": np.nan if gradable == 0 else float(level),
                "raw_grade": float(level),
                "gradable": gradable,
                "dme": np.nan,
                "quality_label": q_label,
                "license": "eyepacs_kaggle_nc",
                "official_split": "train",
            }
        )

    # Test split (53,576)
    te_df = pd.read_csv(ep_dir / "retinopathy_solution.csv")
    for img, level in zip(te_df["image"].astype(str), te_df["level"].astype(int)):
        pid, side = img.split("_", 1)
        q_code = eq_map.get(img, None)
        q_label = EYEQ_MAP[q_code] if q_code is not None else "NA"
        gradable = 0 if q_label == "Reject" else 1
        rows.append(
            {
                "image_uid": f"eyepacs_{img}",
                "dataset": "EyePACS",
                "orig_path": str(ep_dir / "test" / f"{img}.jpeg"),
                "patient_id": f"eyepacs:{pid}",
                "eye": "L" if side.lower().startswith("l") else "R",
                "grade": np.nan if gradable == 0 else float(level),
                "raw_grade": float(level),
                "gradable": gradable,
                "dme": np.nan,
                "quality_label": q_label,
                "license": "eyepacs_kaggle_nc",
                "official_split": "test_pool",
            }
        )

    out = pd.DataFrame(rows)
    _check_exists(out["orig_path"].tolist(), "EyePACS")
    return out


def ingest_aptos(data_root: Path) -> pd.DataFrame:
    ap_dir = data_root / "raw" / "APTOS"
    df = pd.read_csv(ap_dir / "train.csv")
    rows = []
    for img_id, diag in zip(df["id_code"].astype(str), df["diagnosis"].astype(int)):
        rows.append(
            {
                "image_uid": f"aptos_{img_id}",
                "dataset": "APTOS",
                "orig_path": str(ap_dir / "train_images" / f"{img_id}.png"),
                "patient_id": None,  # assigned as dup:<dup_group_id> in splits
                "eye": "NA",
                "grade": float(diag),
                "raw_grade": float(diag),
                "gradable": 1,
                "dme": np.nan,
                "quality_label": "NA",
                "license": "aptos_kaggle_nc",
                "official_split": "train",
            }
        )
    out = pd.DataFrame(rows)
    _check_exists(out["orig_path"].tolist(), "APTOS")
    return out


def ingest_ddr(data_root: Path) -> pd.DataFrame:
    ddr_dir = data_root / "raw" / "DDR" / "DDR-dataset" / "DR_grading"
    rows = []
    for sp in ("train", "valid", "test"):
        df = pd.read_csv(ddr_dir / f"{sp}.txt", sep=r"\s+", names=["img", "grade"])
        for img_name, g in zip(df["img"].astype(str), df["grade"].astype(int)):
            stem = img_name.rsplit(".", 1)[0]
            gradable = 0 if g == 5 else 1
            rows.append(
                {
                    "image_uid": f"ddr_{stem}",
                    "dataset": "DDR",
                    "orig_path": str(ddr_dir / sp / img_name),
                    "patient_id": None,
                    "eye": "NA",
                    "grade": np.nan if gradable == 0 else float(g),
                    "raw_grade": float(g),
                    "gradable": gradable,
                    "dme": np.nan,
                    "quality_label": "Reject" if gradable == 0 else "Adequate",
                    "license": "CC-BY-NC-SA-4.0",
                    "official_split": sp,
                }
            )
    out = pd.DataFrame(rows)
    _check_exists(out["orig_path"].tolist(), "DDR")
    return out


def _resolve_deepdrid_path(dd_dir: Path, split_folder: str, image_path: str | None, pid: str, image_id: str) -> str:
    cands = []
    if image_path:
        parts = image_path.replace("\\", "/").strip("/").split("/")
        cands.append(dd_dir / parts[0] / "Images" / Path(*parts[1:]))
        cands.append(dd_dir / Path(*parts))
    cands.append(dd_dir / split_folder / "Images" / str(pid) / f"{image_id}.jpg")
    cands.append(dd_dir / split_folder / str(pid) / f"{image_id}.jpg")
    for c in cands:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(f"DeepDRiD image not found for {split_folder}/{pid}/{image_id}")


def ingest_deepdrid(data_root: Path) -> pd.DataFrame:
    dd_dir = data_root / "raw" / "DeepDRiD" / "regular_fundus_images"
    rows = []

    for sp, folder, csv_name in (
        ("train", "regular-fundus-training", "regular-fundus-training.csv"),
        ("valid", "regular-fundus-validation", "regular-fundus-validation.csv"),
    ):
        df = pd.read_csv(dd_dir / folder / csv_name)
        grades = df["left_eye_DR_Level"].fillna(df["right_eye_DR_Level"])
        for idx, row in df.iterrows():
            img_id = str(row["image_id"]).strip()
            pid = str(row["patient_id"]).strip()
            g = float(grades.iloc[idx])
            oq = int(row["Overall quality"])
            path = _resolve_deepdrid_path(dd_dir, folder, str(row["image_path"]), pid, img_id)
            rows.append(
                {
                    "image_uid": f"deepdrid_{img_id}",
                    "dataset": "DeepDRiD",
                    "orig_path": path,
                    "patient_id": f"deepdrid:{pid}",
                    "eye": "L" if "_l" in img_id.lower() else "R",
                    "grade": g,
                    "raw_grade": g,
                    "gradable": 1,
                    "dme": np.nan,
                    "quality_label": "Good" if oq == 1 else "Usable",
                    "license": "CC-BY-SA",
                    "official_split": sp,
                }
            )

    eval_dir = dd_dir / "Online-Challenge1&2-Evaluation"
    df_dr = pd.read_excel(eval_dir / "Challenge1_labels.xlsx")
    df_q = pd.read_excel(eval_dir / "Challenge2_labels.xlsx")
    merged = df_dr.merge(df_q[["image_id", "Overall quality"]], on="image_id", how="inner")
    for _, row in merged.iterrows():
        img_id = str(row["image_id"]).strip()
        pid = img_id.split("_", 1)[0]
        g = float(row["DR_Levels"])
        oq = int(row["Overall quality"])
        path = _resolve_deepdrid_path(dd_dir, "Online-Challenge1&2-Evaluation", None, pid, img_id)
        rows.append(
            {
                "image_uid": f"deepdrid_{img_id}",
                "dataset": "DeepDRiD",
                "orig_path": path,
                "patient_id": f"deepdrid:{pid}",
                "eye": "L" if "_l" in img_id.lower() else "R",
                "grade": g,
                "raw_grade": g,
                "gradable": 1,
                "dme": np.nan,
                "quality_label": "Good" if oq == 1 else "Usable",
                "license": "CC-BY-SA",
                "official_split": "test",
            }
        )

    out = pd.DataFrame(rows)
    _check_exists(out["orig_path"].tolist(), "DeepDRiD")
    return out


def ingest_messidor2(data_root: Path) -> pd.DataFrame:
    m2_dir = data_root / "external" / "Messidor-2"
    imgs_dir = m2_dir / "IMAGES"
    disk_map = {fn.lower(): fn for fn in os.listdir(imgs_dir)}

    # Parse messidor-2.csv (left;right pairs) for exam-level patient_id and laterality
    pair_file = m2_dir / "messidor-2.csv"
    exam_map: dict[str, tuple[str, str]] = {}
    pairs_df = pd.read_csv(pair_file)
    col = pairs_df.columns[0]
    for exam_idx, val in enumerate(pairs_df[col].astype(str)):
        parts = [p.strip() for p in val.split(";")]
        if len(parts) == 2:
            exam_map[parts[0].lower()] = (f"messidor2:{exam_idx:04d}", "L")
            exam_map[parts[1].lower()] = (f"messidor2:{exam_idx:04d}", "R")

    df = pd.read_csv(m2_dir / "messidor_data.csv")
    rows = []
    for _, row in df.iterrows():
        img_id = str(row["image_id"]).strip()
        key = img_id.lower()
        if key not in disk_map:
            raise FileNotFoundError(f"Messidor-2 missing image {img_id}")
        real_fn = disk_map[key]
        gradable = int(row["adjudicated_gradable"])
        grade = np.nan if gradable == 0 else float(row["adjudicated_dr_grade"])
        dme_raw = row["adjudicated_dme"]
        dme = np.nan if (gradable == 0 or pd.isna(dme_raw)) else float(int(dme_raw) >= 1)
        pid, eye = exam_map.get(key, (f"messidor2:{img_id}", "NA"))
        rows.append(
            {
                "image_uid": f"m2_{img_id.rsplit('.', 1)[0]}",
                "dataset": "Messidor-2",
                "orig_path": str(imgs_dir / real_fn),
                "patient_id": pid,
                "eye": eye,
                "grade": grade,
                "raw_grade": grade,
                "gradable": gradable,
                "dme": dme,
                "quality_label": "Reject" if gradable == 0 else "Adequate",
                "license": "messidor2_nc",
                "official_split": "ext_test",
            }
        )
    out = pd.DataFrame(rows)
    _check_exists(out["orig_path"].tolist(), "Messidor-2")
    return out


def ingest_idrid(data_root: Path) -> pd.DataFrame:
    id_dir = data_root / "external" / "IDRiD" / "B. Disease Grading"
    gt_dir = id_dir / "2. Groundtruths"
    im_dir = id_dir / "1. Original Images"

    specs = (
        ("tr", "a. IDRiD_Disease Grading_Training Labels.csv", "a. Training Set"),
        ("te", "b. IDRiD_Disease Grading_Testing Labels.csv", "b. Testing Set"),
    )
    rows = []
    for prefix, csv_name, img_sub in specs:
        df = pd.read_csv(gt_dir / csv_name)
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            name = str(row["Image name"]).strip()
            if not name or name.lower() == "nan":
                continue
            g = float(row["Retinopathy grade"])
            dme_risk = float(row["Risk of macular edema"])
            uid = f"idrid_{prefix}_{name}"
            rows.append(
                {
                    "image_uid": uid,
                    "dataset": "IDRiD",
                    "orig_path": str(im_dir / img_sub / f"{name}.jpg"),
                    "patient_id": uid,
                    "eye": "NA",
                    "grade": g,
                    "raw_grade": g,
                    "gradable": 1,
                    "dme": float(dme_risk >= 1),
                    "quality_label": "Good",
                    "license": "CC-BY-4.0",
                    "official_split": "ext_test",
                }
            )
    out = pd.DataFrame(rows)
    _check_exists(out["orig_path"].tolist(), "IDRiD")
    return out


def ingest_all(data_root: Path) -> pd.DataFrame:
    frames = [
        ingest_eyepacs_and_eyeq(data_root),
        ingest_aptos(data_root),
        ingest_ddr(data_root),
        ingest_deepdrid(data_root),
        ingest_messidor2(data_root),
        ingest_idrid(data_root),
    ]
    df = pd.concat(frames, ignore_index=True)
    assert df["image_uid"].is_unique, "Duplicate image_uid detected!"
    print("=== Ingestion Summary ===")
    for ds, sub in df.groupby("dataset"):
        vc = sub["grade"].value_counts(dropna=False).sort_index().to_dict()
        q_vc = sub["quality_label"].value_counts(dropna=False).to_dict()
        print(f"  {ds:10s}: total={len(sub):6d}, gradable={int(sub['gradable'].sum()):6d}, grades={vc}, quality={q_vc}")
    return df
