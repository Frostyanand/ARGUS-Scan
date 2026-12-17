"""Download and verify ARGUS-Scan model checkpoints from Google Drive."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

# Public Google Drive archive containing the 7 v2 model files + calibration.json.
GDRIVE_MODEL_ZIP_URL = "https://drive.google.com/file/d/1_brPnrezzte3h3T2h7uOnogY-Whea5vp/view?usp=sharing"

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "dr" / "outputs" / "models"
CALIBRATION_PATH = REPO_ROOT / "dr" / "outputs" / "calibration.json"

REQUIRED_MODELS: dict[str, int] = {
    "iqa_ema.pt": 50 * 1024 * 1024,
    "cal_artifacts.pkl": 1 * 1024 * 1024,
    "m1_dinov3_f0_ema.pt": 500 * 1024 * 1024,
    "m2_convnext_f0_ema.pt": 150 * 1024 * 1024,
    "m2_convnext_f1_ema.pt": 150 * 1024 * 1024,
    "m3_effnet_f0_ema.pt": 100 * 1024 * 1024,
    "m3_effnet_f1_ema.pt": 100 * 1024 * 1024,
}


def verify_models() -> list[str]:
    """Return list of missing or undersized required model files."""
    problems: list[str] = []
    for fname, min_bytes in REQUIRED_MODELS.items():
        path = MODELS_DIR / fname
        if not path.is_file():
            problems.append(f"{fname} (missing)")
        elif path.stat().st_size < min_bytes:
            problems.append(f"{fname} (incomplete: {path.stat().st_size} bytes)")
    return problems


def extract_archive(zip_path: Path) -> None:
    """Extract required model files from zip archive regardless of subfolder nesting."""
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(
            f"Downloaded file is not a valid ZIP archive: {zip_path}. "
            "Verify the Google Drive link points to a publicly shared .zip file."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    target_names = set(REQUIRED_MODELS.keys())

    with zipfile.ZipFile(zip_path, "r") as zf:
        extracted = 0
        for member in zf.infolist():
            if member.is_dir():
                continue
            base = Path(member.filename).name
            if base in target_names:
                dest = MODELS_DIR / base
            elif base == "calibration.json":
                dest = CALIBRATION_PATH
            else:
                continue

            print(f"[ARGUS Setup] Extracting {base} -> {dest}")
            with zf.open(member, "r") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted += 1

    if extracted == 0:
        raise RuntimeError("No expected ARGUS model checkpoints were found inside the archive.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify ARGUS-Scan model checkpoints.")
    parser.add_argument("--check", action="store_true", help="Only verify existing checkpoints without downloading.")
    parser.add_argument("--local-zip", type=Path, help="Extract checkpoints from a local zip archive.")
    args = parser.parse_args()

    problems = verify_models()
    if not problems:
        print(f"[ARGUS Setup] All {len(REQUIRED_MODELS)} model checkpoints verified in {MODELS_DIR}.")
        return 0

    if args.check:
        print("[ARGUS Setup] Checkpoint verification failed:")
        for p in problems:
            print(f"  - {p}")
        return 1

    if args.local_zip:
        if not args.local_zip.is_file():
            print(f"[ARGUS Setup] Local zip not found: {args.local_zip}", file=sys.stderr)
            return 1
        extract_archive(args.local_zip)
    else:
        url = os.environ.get("ARGUS_MODELS_ZIP_URL", GDRIVE_MODEL_ZIP_URL).strip()
        if "REPLACE_WITH_GOOGLE_DRIVE_FILE_ID" in url or not url:
            print(
                "[ARGUS Setup] Model archive URL is currently a placeholder.\n"
                "  Update GDRIVE_MODEL_ZIP_URL in scripts/download_models.py (or set ARGUS_MODELS_ZIP_URL)\n"
                "  with the shared Google Drive zip URL containing the 7 files for dr/outputs/models/,\n"
                "  or pass --local-zip <path-to-models.zip>.",
                file=sys.stderr,
            )
            return 2

        try:
            import gdown
        except ImportError:
            print("[ARGUS Setup] Missing gdown package. Run pip install -r requirements.txt first.", file=sys.stderr)
            return 1

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_zip = Path(tmpdir) / "argus_models.zip"
            print(f"[ARGUS Setup] Downloading model archive from Google Drive...")
            out = gdown.download(url=url, output=str(tmp_zip), quiet=False, fuzzy=True)
            if not out or not tmp_zip.is_file():
                print("[ARGUS Setup] Google Drive download failed.", file=sys.stderr)
                return 1
            extract_archive(tmp_zip)

    remaining = verify_models()
    if remaining:
        print("[ARGUS Setup] Verification failed after extraction:", file=sys.stderr)
        for p in remaining:
            print(f"  - {p}", file=sys.stderr)
        return 1

    print(f"[ARGUS Setup] All {len(REQUIRED_MODELS)} model checkpoints installed and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
