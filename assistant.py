"""Safety layer on top of the ensemble's probabilities (Round 1, see PLAN_v2_round1.md).

Pure numpy and deterministic. Input: ensemble probabilities (N, 22) plus the per-member top-1 classes.
Every parameter comes from model/assistant_config.json, all fitted on VALIDATION only by analysis/round1.py.
"""
import numpy as np

EPS = 1e-12


def calibrate(P, T):
    """Temperature scaling of averaged probabilities: p_T proportional to p^(1/T)."""
    L = np.log(np.clip(P, EPS, 1)) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def adjust(PT, log_prior, tau):
    """Logit adjustment (Menon et al., ICLR 2021). Returns renormalised adjusted probabilities."""
    S = np.log(np.clip(PT, EPS, 1)) - tau * log_prior
    S -= S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def run(P, member_top1, cfg):
    """Apply steps 1-6. Returns a dict of arrays, one entry per image."""
    classes = cfg["classes"]
    patho = np.array([c in cfg["pathological_classes"] for c in classes])
    PT = calibrate(P, cfg["temperature"])
    PA = adjust(PT, np.log(np.array(cfg["train_prior"])), cfg["tau"])
    top = PA.argmax(1)
    conf = PA.max(1)
    agree = (np.asarray(member_top1) == np.asarray(member_top1)[:, :1]).all(1)
    path_score = PT[:, patho].sum(1)
    return {
        "probs_calibrated": PT,
        "probs_adjusted": PA,
        "top_class": top,
        "confidence": conf,
        "auto_A": conf >= cfg["threshold_A_acc95"],          # operating point A: >=95% accuracy on validation
        "auto_B": conf >= cfg["threshold_B_cov80"],          # operating point B: 80% coverage on validation
        "members_agree": agree,
        "conformal_set_95": PT >= 1 - cfg["conformal_qhat"]["0.05"],
        "conformal_set_90": PT >= 1 - cfg["conformal_qhat"]["0.1"],
        "pathology_score": path_score,
        "pathology_flag_default": patho[top],
        "pathology_flag_highsens": path_score >= cfg["pathology_threshold_sens95"],
    }
