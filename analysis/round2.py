"""Round 2 analysis, following PLAN_v4_round2.md exactly (selection on validation only)."""
import os, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score, matthews_corrcoef
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {"cnx": "convnext_t384", "cnx2": "convnextv2_t384", "env2": "effnetv2s384", "eva": "eva02_s336"}
OUT = os.path.join(ROOT, "results", "round2", "analysis"); os.makedirs(OUT, exist_ok=True)

def path(exp, short):
    run = RUNS[short]
    if exp == "s42":
        return os.path.join(ROOT, "results", "predictions", f"probs_{run}.npz")
    return os.path.join(ROOT, "results", "round2", f"gi-r2-{exp}-{short}", f"probs_{run}.npz")

def mets(y, p, K):
    return {"macro_f1": f1_score(y, p, labels=list(range(K)), average="macro", zero_division=0),
            "accuracy": accuracy_score(y, p), "mcc": matthews_corrcoef(y, p)}

def choose(z, yv, K):
    best = None
    for k in z.files:
        if not k.endswith("|val"): continue
        f = f1_score(yv, z[k].argmax(1), labels=list(range(K)), average="macro", zero_division=0)
        if best is None or f > best[0]: best = (f, k[:-4])
    return best

rows, ens, choices = [], {}, {}
for exp in ["s42", "s7", "s2024", "hk"]:
    Pv, Pt = [], []
    for short, run in RUNS.items():
        z = np.load(path(exp, short), allow_pickle=True)
        yv, yt = z["y_val"], z["y_test"]; classes = [str(c) for c in z["classes"]]; K = len(classes)
        f, key = choose(z, yv, K)
        pv, pt = z[key + "|val"], z[key + "|test"]
        Pv.append(pv); Pt.append(pt)
        choices[f"{exp}/{run}"] = key
        rows.append({"exp": exp, "model": run, "choice": key,
                     **{"val_" + a: b for a, b in mets(yv, pv.argmax(1), K).items()},
                     **{"test_" + a: b for a, b in mets(yt, pt.argmax(1), K).items()}})
    Pv, Pt = np.mean(Pv, 0), np.mean(Pt, 0)
    ens[exp] = (Pv, Pt)
    rows.append({"exp": exp, "model": "ENSEMBLE", "choice": "mean of 4",
                 **{"val_" + a: b for a, b in mets(yv, Pv.argmax(1), K).items()},
                 **{"test_" + a: b for a, b in mets(yt, Pt.argmax(1), K).items()}})
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)

S = {}
seeds = ["s42", "s7", "s2024"]
# rule 3: mean +- SD over seeds
stab = []
for m in list(RUNS.values()) + ["ENSEMBLE"]:
    d = df[(df.model == m) & df.exp.isin(seeds)]
    r = {"model": m}
    for c in ["test_macro_f1", "test_accuracy", "test_mcc", "val_macro_f1"]:
        r[c + "_mean"] = d[c].mean(); r[c + "_sd"] = d[c].std(ddof=1)
        r[c + "_per_seed"] = [round(x, 4) for x in d[c]]
    stab.append(r)
S["seed_stability"] = stab
# rule 4: 12-run seed ensemble
Pv12 = np.mean([ens[e][0] for e in seeds], 0); Pt12 = np.mean([ens[e][1] for e in seeds], 0)
v12 = mets(yv, Pv12.argmax(1), K); t12 = mets(yt, Pt12.argmax(1), K)
v42 = df[(df.exp == "s42") & (df.model == "ENSEMBLE")].val_macro_f1.item()
S["seed_ensemble_12"] = {"val": v12, "test": t12, "val_s42": v42,
                         "claimed": bool(v12["macro_f1"] > v42 + 0.005)}
# rule 5: HK decision
ensv = df[(df.model == "ENSEMBLE") & df.exp.isin(seeds)].val_macro_f1
thr = ensv.mean() + 2 * ensv.std(ddof=1)
hkv = df[(df.exp == "hk") & (df.model == "ENSEMBLE")].val_macro_f1.item()
hkt = df[(df.exp == "hk") & (df.model == "ENSEMBLE")].test_macro_f1.item()
pc = {}
for e in seeds + ["hk"]:
    f = f1_score(yt, ens[e][1].argmax(1), labels=list(range(K)), average=None, zero_division=0)
    pc[e] = dict(zip(classes, f))
hk_classes = ["Barretts esophagus", "Cecum", "Esophagitis", "Dyed-lifted-polyps", "Dyed-resection-margins", "Retroflex rectum"]
pcr = []
for c in hk_classes:
    v = [pc[e][c] for e in seeds]
    pcr.append({"class": c, "noHK_mean": np.mean(v), "noHK_sd": np.std(v, ddof=1), "HK": pc["hk"][c]})
pd.DataFrame(pcr).to_csv(os.path.join(OUT, "hk_per_class_test_f1.csv"), index=False)
S["hk"] = {"val_macro_f1": hkv, "threshold_mean_plus_2sd": thr, "noHK_val_mean": ensv.mean(), "noHK_val_sd": ensv.std(ddof=1),
           "helpful": bool(hkv > thr), "test_macro_f1": hkt, "per_class_test_f1": pcr}
S["baseline"] = {"repro": 0.7380, "printed": 0.7211}
S["choices"] = choices
json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=2, default=float)
pd.set_option("display.width", 200)
print(df.round(4).to_string())
print(json.dumps({k: S[k] for k in ["seed_ensemble_12", "hk"]}, indent=1, default=lambda x: round(float(x), 4)))
for r in stab: print(r["model"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "model"})
