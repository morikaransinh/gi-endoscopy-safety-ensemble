"""Round 1 (PLAN_v2_round1.md): calibration, logit adjustment, refer-to-doctor, disagreement, conformal, triage.

Fits every parameter on VALIDATION, saves model/assistant_config.json, then evaluates once on TEST
with the same assistant.run() code the deployed tool uses.

    python analysis/round1.py
"""
import json, math, os, sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, accuracy_score, matthews_corrcoef, precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import assistant as A  # noqa: E402

PRED = os.path.join(ROOT, "results", "predictions")
OUT = os.path.join(ROOT, "results", "round1")
os.makedirs(OUT, exist_ok=True)
MEMBERS = {"convnext_t384": ("swa", "end_to_end"), "convnextv2_t384": ("best", "end_to_end"),
           "effnetv2s384": ("swa", "head_rus"), "eva02_s336": ("best", "head_rus")}
PATHO = ["Barretts esophagus", "Blood in lumen", "Colon diverticula", "Colon polyps", "Colorectal cancer",
         "Esophagitis", "Gastric polyps", "Mucosal inflammation large bowel"]
rng_seed = 0


# ------------------------------------------------------------------ helpers
def mets(y, p, K):
    L = list(range(K))
    return {"macro_f1": f1_score(y, p, labels=L, average="macro", zero_division=0),
            "macro_precision": precision_score(y, p, labels=L, average="macro", zero_division=0),
            "macro_recall": recall_score(y, p, labels=L, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, p), "mcc": matthews_corrcoef(y, p)}


def ece(P, y, bins=15):
    c, pred = P.max(1), P.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - c[m].mean())
    return float(e)


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def boot_ci(y, p, K, n=2000):
    r = np.random.default_rng(rng_seed)
    v = [f1_score(y[i], p[i], labels=list(range(K)), average="macro", zero_division=0)
         for i in (r.integers(0, len(y), len(y)) for _ in range(n))]
    return [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]


def paired(y, pa, pb, K, n=2000):
    r = np.random.default_rng(rng_seed)
    d = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        d.append(f1_score(y[i], pa[i], labels=list(range(K)), average="macro", zero_division=0)
                 - f1_score(y[i], pb[i], labels=list(range(K)), average="macro", zero_division=0))
    d = np.array(d)
    return {"mean_diff": round(float(d.mean()), 4), "ci95": [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])],
            "share_positive": round(float((d > 0).mean()), 3)}


def r4(x):
    return round(float(x), 4)


# ------------------------------------------------------------------ load
Pv, Pt, Mv, Mt = [], [], [], []
for run, (w, h) in MEMBERS.items():
    z = np.load(os.path.join(PRED, f"probs_{run}.npz"), allow_pickle=True)
    pv, pt = z[f"{w}|{h}|val"], z[f"{w}|{h}|test"]
    Pv.append(pv); Pt.append(pt); Mv.append(pv.argmax(1)); Mt.append(pt.argmax(1))
    yv, yt, classes = z["y_val"], z["y_test"], [str(c) for c in z["classes"]]
Pv, Pt = np.mean(Pv, 0), np.mean(Pt, 0)
Mv, Mt = np.stack(Mv, 1), np.stack(Mt, 1)
K = len(classes)
assert all(c in classes for c in PATHO)
patho = np.array([c in PATHO for c in classes])
sp = pd.read_csv(os.path.join(PRED, "split_used.csv"))
counts = sp[sp.split == "train"].cls.value_counts().reindex(classes).values
assert not np.isnan(counts).any() and counts.sum() == 4757
prior = counts / counts.sum()
log_prior = np.log(prior)
summary = {"n_val": int(len(yv)), "n_test": int(len(yt))}

# ------------------------------------------------------------------ step 1: temperature (validation)
grid_T = np.exp(np.linspace(np.log(0.25), np.log(4), 400))
T = float(grid_T[np.argmin([nll(A.calibrate(Pv, t), yv) for t in grid_T])])
PTv, PTt = A.calibrate(Pv, T), A.calibrate(Pt, T)
summary["step1_calibration"] = {
    "temperature": r4(T),
    "val": {"ece_before": r4(ece(Pv, yv)), "ece_after": r4(ece(PTv, yv)), "nll_before": r4(nll(Pv, yv)), "nll_after": r4(nll(PTv, yv))},
    "test": {"ece_before": r4(ece(Pt, yt)), "ece_after": r4(ece(PTt, yt)), "nll_before": r4(nll(Pt, yt)), "nll_after": r4(nll(PTt, yt))}}

# ------------------------------------------------------------------ step 2: logit adjustment (validation)
taus = np.round(np.arange(0, 2.0001, 0.1), 2)
tau_rows = []
for tau in taus:
    pv_lab = A.adjust(PTv, log_prior, tau).argmax(1)
    tau_rows.append({"tau": float(tau), **{f"val_{k}": r4(v) for k, v in mets(yv, pv_lab, K).items()}})
tau_df = pd.DataFrame(tau_rows)
best = tau_df.val_macro_f1.max()
tau_star = float(tau_df[tau_df.val_macro_f1 >= best - 0.002].tau.min())
pt0 = PTt.argmax(1)
PAt = A.adjust(PTt, log_prior, tau_star)
pt1 = PAt.argmax(1)
# test numbers for the whole tau curve are REPORTED only (not used for the choice)
tau_df["test_macro_f1"] = [r4(mets(yt, A.adjust(PTt, log_prior, t).argmax(1), K)["macro_f1"]) for t in taus]
tau_df.to_csv(os.path.join(OUT, "step2_tau_curve.csv"), index=False)
m0, m1 = mets(yt, pt0, K), mets(yt, pt1, K)
succ = (m1["macro_recall"] > m0["macro_recall"]) and (m1["macro_f1"] >= m0["macro_f1"] - 0.005)
pc = pd.DataFrame({"class": classes, "train_images": counts, "test_images": np.bincount(yt, minlength=K),
                   "recall_before": recall_score(yt, pt0, labels=list(range(K)), average=None, zero_division=0).round(3),
                   "recall_after": recall_score(yt, pt1, labels=list(range(K)), average=None, zero_division=0).round(3),
                   "f1_before": f1_score(yt, pt0, labels=list(range(K)), average=None, zero_division=0).round(3),
                   "f1_after": f1_score(yt, pt1, labels=list(range(K)), average=None, zero_division=0).round(3)})
pc.to_csv(os.path.join(OUT, "step2_per_class.csv"), index=False)
summary["step2_logit_adjustment"] = {
    "tau_chosen_on_val": tau_star, "val_macro_f1_at_tau0": r4(tau_df.val_macro_f1[0]), "val_macro_f1_at_tau": r4(best),
    "test_before": {k: r4(v) for k, v in m0.items()}, "test_after": {k: r4(v) for k, v in m1.items()},
    "test_macro_f1_ci_before": boot_ci(yt, pt0, K), "test_macro_f1_ci_after": boot_ci(yt, pt1, K),
    "paired_after_minus_before": paired(yt, pt1, pt0, K), "success_criterion_met": bool(succ),
    "classes_recall_up": int((pc.recall_after > pc.recall_before).sum()),
    "classes_recall_down": int((pc.recall_after < pc.recall_before).sum())}

# ------------------------------------------------------------------ step 3: refer-to-doctor (validation thresholds)
PAv = A.adjust(PTv, log_prior, tau_star)
cv, okv = PAv.max(1), PAv.argmax(1) == yv
order = np.argsort(-cv, kind="stable")
cum = np.cumsum(okv[order]) / np.arange(1, len(cv) + 1)
k_ok = np.where(cum >= 0.95)[0]
thr_A = float(cv[order][k_ok.max()]) if len(k_ok) else 1.0
thr_B = float(np.quantile(cv, 0.20))
ct, okt = PAt.max(1), pt1 == yt


def op(thr):
    acc_m = ct >= thr
    return {"threshold": r4(thr), "coverage": r4(acc_m.mean()), "n_referred": int((~acc_m).sum()),
            "accuracy_accepted": r4(okt[acc_m].mean()) if acc_m.any() else None,
            "macro_f1_accepted": r4(f1_score(yt[acc_m], pt1[acc_m], labels=list(range(K)), average="macro", zero_division=0)),
            "accuracy_referred": r4(okt[~acc_m].mean()) if (~acc_m).any() else None,
            "val_coverage": r4((cv >= thr).mean()), "val_accuracy_accepted": r4(okv[cv >= thr].mean())}


rc = []
o_t = np.argsort(-ct, kind="stable")
cum_t = np.cumsum(okt[o_t]) / np.arange(1, len(ct) + 1)
for cov in np.arange(0.5, 1.0001, 0.05):
    k = max(1, int(round(cov * len(ct))))
    rc.append({"coverage": round(float(cov), 2), "accuracy_accepted": r4(cum_t[k - 1]), "error_accepted": r4(1 - cum_t[k - 1])})
pd.DataFrame(rc).to_csv(os.path.join(OUT, "step3_risk_coverage_test.csv"), index=False)
summary["step3_refer_to_doctor"] = {"A_val_acc95": op(thr_A), "B_val_cov80": op(thr_B),
                                    "aurc_test": r4(np.mean(1 - cum_t)), "accuracy_all_test": r4(okt.mean())}

# ------------------------------------------------------------------ step 4: disagreement (no tuning)
ag = (Mt == Mt[:, :1]).all(1)
summary["step4_disagreement"] = {"share_flagged": r4((~ag).mean()), "n_flagged": int((~ag).sum()),
                                 "accuracy_agreed": r4(okt[ag].mean()), "accuracy_flagged": r4(okt[~ag].mean()),
                                 "share_of_all_errors_caught": r4((~okt & ~ag).sum() / max((~okt).sum(), 1))}

# ------------------------------------------------------------------ step 5: conformal sets (validation calibration)
qhat = {}
conf_rows, cc = {}, []
sv = 1 - PTv[np.arange(len(yv)), yv]
n = len(sv)
for a in (0.05, 0.1):
    lvl = min(1.0, math.ceil((n + 1) * (1 - a)) / n)
    q = float(np.quantile(sv, lvl, method="higher"))
    qhat[str(a)] = q
    S = PTt >= 1 - q
    cov = S[np.arange(len(yt)), yt]
    sz = S.sum(1)
    conf_rows[str(a)] = {"target_coverage": 1 - a, "qhat": r4(q), "test_coverage": r4(cov.mean()),
                         "avg_set_size": r4(sz.mean()), "share_single_class": r4((sz == 1).mean()),
                         "share_empty": r4((sz == 0).mean())}
    for k_, c in enumerate(classes):
        m = yt == k_
        cc.append({"alpha": a, "class": c, "test_images": int(m.sum()), "coverage": r4(cov[m].mean())})
pd.DataFrame(cc).to_csv(os.path.join(OUT, "step5_conformal_per_class.csv"), index=False)
summary["step5_conformal"] = conf_rows

# ------------------------------------------------------------------ step 6: triage (validation threshold)
psv, pst = PTv[:, patho].sum(1), PTt[:, patho].sum(1)
posv = np.sort(psv[patho[yv]])
thr_P = float(posv[int(math.floor(0.05 * len(posv)))])
pos_t = patho[yt]


def tri(flag):
    return {"sensitivity": r4(flag[pos_t].mean()), "specificity": r4((~flag[~pos_t]).mean()),
            "share_flagged": r4(flag.mean()), "n_pathological_test": int(pos_t.sum()),
            "missed_pathological": int((~flag & pos_t).sum())}


f_def, f_hs = patho[pt1], pst >= thr_P
tri_pc = [{"class": c, "test_images": int((yt == k_).sum()), "flag_rate_default": r4(f_def[yt == k_].mean()),
           "flag_rate_highsens": r4(f_hs[yt == k_].mean())} for k_, c in enumerate(classes) if patho[k_]]
pd.DataFrame(tri_pc).to_csv(os.path.join(OUT, "step6_triage_per_pathology.csv"), index=False)
summary["step6_triage"] = {"threshold_sens95_on_val": r4(thr_P), "val_sensitivity": r4((psv[patho[yv]] >= thr_P).mean()),
                           "default": tri(f_def), "high_sensitivity": tri(f_hs)}

# ------------------------------------------------------------------ step 7: save config + verify assistant.run
cfg = {"classes": classes, "pathological_classes": PATHO, "train_prior": prior.tolist(), "temperature": T,
       "tau": tau_star, "threshold_A_acc95": thr_A, "threshold_B_cov80": thr_B, "conformal_qhat": qhat,
       "pathology_threshold_sens95": thr_P, "fitted_on": "validation split (1,587 images), PLAN_v2_round1.md"}
json.dump(cfg, open(os.path.join(ROOT, "model", "assistant_config.json"), "w"), indent=2)
R = A.run(Pt, Mt, cfg)
checks = {"top_class": bool((R["top_class"] == pt1).all()), "auto_A": bool((R["auto_A"] == (ct >= thr_A)).all()),
          "agree": bool((R["members_agree"] == ag).all()), "pathology_highsens": bool((R["pathology_flag_highsens"] == f_hs).all()),
          "conformal95": bool((R["conformal_set_95"] == (PTt >= 1 - qhat["0.05"])).all())}
summary["step7_assistant_check"] = checks
# rule used by predict_assistant.py: AUTO only if confident (point B) AND all 4 models agree.
# Defined after looking at VALIDATION numbers only (exploratory addition, not in the original plan).
okv_all = PAv.argmax(1) == yv
agv = (Mv == Mv[:, :1]).all(1)
auto_v, auto_t = (cv >= thr_B) & agv, (ct >= thr_B) & ag
summary["step7_tool_rule_conf_and_agree"] = {
    "val": {"coverage": r4(auto_v.mean()), "accuracy_auto": r4(okv_all[auto_v].mean())},
    "test": {"coverage": r4(auto_t.mean()), "accuracy_auto": r4(okt[auto_t].mean()),
             "macro_f1_auto": r4(f1_score(yt[auto_t], pt1[auto_t], labels=list(range(K)), average="macro", zero_division=0)),
             "accuracy_referred": r4(okt[~auto_t].mean()), "n_referred": int((~auto_t).sum()),
             "pathological_auto_and_wrong": int((auto_t & ~okt & patho[yt]).sum())}}
assert all(checks.values()), checks
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=1))
