"""Apply PLAN.md decision rules to the baseline-study outputs and write report/results.md.

python analyze_bl.py   (reads results/gi-bl-*/, writes report/)
"""
import glob, itertools, json, os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("BL_RES", os.path.join(HERE, "results"))
OUT = os.environ.get("BL_REPORT", os.path.join(HERE, "report"))
os.makedirs(OUT, exist_ok=True)
PAPER = {"macro_f1": 0.7211, "macro_precision": 0.7214, "macro_recall": 0.7330, "accuracy": 0.8411, "mcc": 0.8191}
OURS_BEFORE = {"macro_f1": 0.692, "accuracy": 0.834, "mcc": 0.815}
TIE = 0.005


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def mets(y, p, K):
    lab = list(range(K))
    return {"macro_f1": f1_score(y, p, labels=lab, average="macro", zero_division=0),
            "macro_precision": precision_score(y, p, labels=lab, average="macro", zero_division=0),
            "macro_recall": recall_score(y, p, labels=lab, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, p), "mcc": matthews_corrcoef(y, p)}


def boot(y, p, K, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = [f1_score(y[i], p[i], labels=list(range(K)), average="macro", zero_division=0)
         for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5]).round(4).tolist()


def leak_mask(split_df):
    """True for test rows whose near-duplicate group also appears in train/validate (strict dataset-study groups)."""
    meta = pd.read_csv(os.path.join(HERE, "..", "dataset_study", "results", "gi-ds-prep", "meta.csv"), keep_default_na=False)
    g = meta[meta.ds == "gv"].copy()
    g["Filename"] = g.path.map(os.path.basename)
    g["cls"] = g.folder.str.replace("'", "", regex=False).str.strip()
    m = split_df.merge(g[["cls", "Filename", "group"]], on=["cls", "Filename"], how="left")
    sizes = m.groupby("group").split.agg(lambda s: set(s))
    crossing = {k for k, v in sizes.items() if len(v) > 1 and "test" in v}
    return m[m.split == "test"].group.isin(crossing).values


def main():
    npzs = sorted(glob.glob(os.path.join(RES, "gi-bl-[ab]", "probs_*.npz")))
    assert npzs, "no outputs yet"
    split = pd.read_csv(glob.glob(os.path.join(RES, "gi-bl-[ab]", "split_used.csv"))[0])
    leak = leak_mask(split)
    choice, rows = {}, []
    for f in npzs:
        z = np.load(f, allow_pickle=True)
        run = os.path.basename(f)[6:-4]
        yv, yt, classes = z["y_val"], z["y_test"], list(z["classes"])
        K = len(classes)
        best = None
        for k in z.files:
            if not k.endswith("|val"):
                continue
            w, h, _ = k.split("|")
            pv, pt = z[k], z[f"{w}|{h}|test"]
            mv, mt = mets(yv, pv.argmax(1), K), mets(yt, pt.argmax(1), K)
            rows.append({"config": run, "weights": w, "head": h, **{f"val_{a}": b for a, b in mv.items()},
                         **{f"test_{a}": b for a, b in mt.items()}})
            if best is None or mv["macro_f1"] > best[0]:
                best = (mv["macro_f1"], w, h, pv, pt)
        choice[run] = best
    allrows = pd.DataFrame(rows)
    allrows.to_csv(os.path.join(OUT, "all_single_configs.csv"), index=False)
    cand = []
    for run, (vf, w, h, pv, pt) in choice.items():
        cand.append({"config": run, "members": [run], "setting": f"{w} weights, {h}", "pv": pv, "pt": pt})
    runs = list(choice)
    for r in range(2, len(runs) + 1):
        for sub in itertools.combinations(runs, r):
            cand.append({"config": " + ".join(sub), "members": list(sub), "setting": "average of per-model choices",
                         "pv": np.mean([choice[s][3] for s in sub], 0), "pt": np.mean([choice[s][4] for s in sub], 0)})
    table = []
    for c in cand:
        mv, mt = mets(yv, c["pv"].argmax(1), K), mets(yt, c["pt"].argmax(1), K)
        pt_lab = c["pt"].argmax(1)
        lf = f1_score(yt[~leak], pt_lab[~leak], labels=list(range(K)), average="macro", zero_division=0)
        table.append({"config": c["config"], "n_models": len(c["members"]), "setting": c["setting"],
                      "val_macro_f1": mv["macro_f1"], **{f"test_{a}": b for a, b in mt.items()},
                      "test_macro_f1_ci": boot(yt, pt_lab, K), "test_macro_f1_leakfree": lf})
    tab = pd.DataFrame(table).sort_values("val_macro_f1", ascending=False)
    tab.to_csv(os.path.join(OUT, "candidates.csv"), index=False)
    # rule 3
    top = tab.iloc[0]
    singles = tab[tab.n_models == 1]
    pick = top
    if top.n_models > 1 and singles.val_macro_f1.max() >= top.val_macro_f1 - TIE:
        pick = singles.iloc[0]
    pick_c = next(c for c in cand if c["config"] == pick.config)
    pt_lab = pick_c["pt"].argmax(1)
    pcf = f1_score(yt, pt_lab, labels=list(range(K)), average=None, zero_division=0)
    per_class = pd.DataFrame({"class": classes, "test_images": np.bincount(yt, minlength=K), "f1": pcf.round(3)})
    per_class.to_csv(os.path.join(OUT, "chosen_per_class.csv"), index=False)
    # reproduction of the baseline
    repro = None
    rp = glob.glob(os.path.join(RES, "gi-bl-repro", "repro_test_predictions.npz"))
    if rp:
        z = np.load(rp[0], allow_pickle=True)
        repro = mets(z["targets"], z["preds"], len(z["classes"]))
        repro["macro_f1_ci"] = boot(z["targets"], z["preds"], len(z["classes"]))
    dec = {"pick": pick.config, "setting": pick.setting, "val_macro_f1": float(pick.val_macro_f1),
           "test": {a: float(pick[f"test_{a}"]) for a in PAPER}, "test_macro_f1_ci": pick.test_macro_f1_ci,
           "test_macro_f1_leakfree": float(pick.test_macro_f1_leakfree), "n_leak_test_images": int(leak.sum()),
           "beats_paper_macro_f1": bool(pick.test_macro_f1 > PAPER["macro_f1"]), "repro": repro,
           "per_model_choice": {r: {"weights": v[1], "head": v[2], "val_macro_f1": float(v[0])} for r, v in choice.items()}}
    json.dump(dec, open(os.path.join(OUT, "decision.json"), "w"), indent=2, default=str)
    show = tab.copy()
    for col in show.columns:
        if show[col].dtype == float:
            show[col] = show[col].round(4)
    md = ["# Baseline study results", "",
          f"Chosen by PLAN.md rule 3 (validation only): **{pick.config}** ({pick.setting})", "",
          "| Metric (official test, 1,586 images) | DualEncoderNet paper | Reproduction of paper code | Ours before | **Ours now** |",
          "|---|---|---|---|---|"]
    for a in PAPER:
        md.append(f"| {a} | {PAPER[a]:.4f} | {repro[a]:.4f} |" if repro else f"| {a} | {PAPER[a]:.4f} | not run |")
        before = f"{OURS_BEFORE[a]:.3f}" if a in OURS_BEFORE else "–"
        md[-1] += f" {before} | **{pick[f'test_{a}']:.4f}** |"
    md += ["", f"Test macro F1 95% CI: {pick.test_macro_f1_ci}. Leak-free macro F1 (without the {int(leak.sum())} test images "
           f"that have a near-duplicate in train/validation): {pick.test_macro_f1_leakfree:.4f}.", "",
           "## All candidates (sorted by validation macro F1)", "", md_table(show), "",
           "## Per-class F1 of the chosen configuration", "", md_table(per_class)]
    open(os.path.join(OUT, "results.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    main()
