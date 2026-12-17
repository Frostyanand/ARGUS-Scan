"""Helper CLI to manage Kaggle datasets & kernels across primary and secondary accounts."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ACCOUNTS_PATH = Path(r"C:\Vault 1\Frosty Coder\Projects\ARGUS-Eye-Disease Detection\kaggle_accounts.json")


def get_env_for_account(account: str) -> tuple[dict, str]:
    with open(ACCOUNTS_PATH, "r", encoding="utf-8") as f:
        accounts = json.load(f)
    if account not in accounts:
        raise ValueError(f"Unknown account '{account}'. Expected one of {list(accounts.keys())}")
    info = accounts[account]
    env = os.environ.copy()
    env["KAGGLE_USERNAME"] = info["username"]
    env["KAGGLE_API_TOKEN"] = info["token"]
    return env, info["username"]


def run_kaggle(account: str, args: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    env, username = get_env_for_account(account)
    cmd = [sys.executable, "-m", "kaggle", *args]
    return subprocess.run(cmd, env=env, capture_output=capture, text=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-account Kaggle CLI wrapper")
    parser.add_argument("account", choices=["primary", "secondary"])
    parser.add_argument("kaggle_args", nargs=argparse.REMAINDER)
    ns = parser.parse_args()
    args = ns.kaggle_args
    if args and args[0] == "--":
        args = args[1:]
    res = run_kaggle(ns.account, args, capture=False)
    sys.exit(res.returncode)


if __name__ == "__main__":
    main()
