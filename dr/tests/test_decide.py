"""Unit tests for Gate 1, Gate 2, consistency rules, and severe-error guard."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dr.infer.calibrate import apply_decision_rules


def test_decision_rules_and_guards():
    # 4 synthetic cases:
    # 0: ungradable (iqa_reject >= tau_q)
    # 1: consistent negative (grade 0, low p_ref, narrow conformal)
    # 2: consistency flag (grade 1, high p_ref >= t_ref)
    # 3: severe-error guard (grade 1, member P(y>2) >= 0.5 -> abstain)
    s_star = np.array([0.2, 0.1, 1.4, 1.2], dtype=np.float32)
    p_ref = np.array([0.1, 0.05, 0.65, 0.70], dtype=np.float32)
    p_vt = np.array([0.01, 0.01, 0.10, 0.40], dtype=np.float32)
    class_probs = np.array(
        [
            [0.9, 0.05, 0.03, 0.01, 0.01],
            [0.95, 0.03, 0.01, 0.005, 0.005],
            [0.05, 0.10, 0.80, 0.03, 0.02],
            [0.10, 0.15, 0.35, 0.35, 0.05],
        ],
        dtype=np.float32,
    )
    sigma_s = np.array([0.05, 0.05, 0.10, 0.10], dtype=np.float32)
    ood = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    member_p_gt2 = np.array(
        [
            [0.01, 0.01, 0.01],
            [0.01, 0.01, 0.01],
            [0.10, 0.10, 0.10],
            [0.60, 0.10, 0.10],
        ],
        dtype=np.float32,
    )
    iqa_rej = np.array([0.90, 0.01, 0.01, 0.01], dtype=np.float32)

    out = apply_decision_rules(
        s_star=s_star,
        p_ref=p_ref,
        p_vt=p_vt,
        class_probs=class_probs,
        sigma_s=sigma_s,
        ood_scores=ood,
        member_p_gt2=member_p_gt2,
        iqa_p_reject=iqa_rej,
        tau_q=0.50,
        t_ref=0.50,
        t_vt=0.60,
        aps_q_hat=0.80,
        sigma_thr=0.50,
        ood_thr=2.0,
    )
    assert out["status"][0] == "ungradable" and out["triage"][0] == "recapture"
    assert out["status"][1] == "graded" and out["triage"][1] == "rescreen_12m"
    assert out["status"][2] == "graded" and bool(out["grade_flagged"][2]) is True and out["triage"][2] == "refer"
    assert out["status"][3] == "abstain" and "severe_error_guard" in out["abstain_reasons"][3]
