"""Kaggle job: PLAN_v3_xai.md measurements on the official GastroVision TEST split.

The modules (predict.py, assistant.py, xai.py) and assistant_config.json are embedded by build_xai_kernel.py.
"""
import glob, io, json, os, shutil, sys, time, urllib.request
from multiprocessing import Pool

import numpy as np
import pandas as pd

W = "/kaggle/working" if os.path.isdir("/kaggle/working") else "xai_out"
IN = "/kaggle/input" if os.path.isdir("/kaggle/input") else "xai_in"
os.makedirs(W, exist_ok=True)
SRC = __SRC__
for fn, txt in SRC.items():
    open(os.path.join(W, fn), "w", encoding="utf-8").write(txt)
sys.path.insert(0, W)
MD = os.path.join(W, "model")
os.makedirs(MD, exist_ok=True)
cfg_src = [p for p in glob.glob(os.path.join(IN, "**", "config.json"), recursive=True)
           if "members" in open(p).read()][0]
for f in glob.glob(os.path.join(os.path.dirname(cfg_src), "*")):
    shutil.copy(f, MD)
json.dump(__ACFG__, open(os.path.join(MD, "assistant_config.json"), "w"))

import predict as PR, assistant as A, xai as X  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

T0 = time.time()
log = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)
norm = lambda s: s.replace("'", "").strip()
root = [os.path.dirname(h) for h in glob.glob(os.path.join(IN, "**", "Colon polyps"), recursive=True) if os.path.isdir(h)][0]
files = {(norm(d), os.path.basename(f)): f for d in os.listdir(root) for f in glob.glob(os.path.join(root, d, "*"))}
te = pd.read_csv(io.BytesIO(urllib.request.urlopen(
    "https://raw.githubusercontent.com/DebeshJha/GastroVision/main/Split/test.csv", timeout=60).read()))
te["cls"] = te.Class.map(norm)
te["path"] = [files[(c, f)] for c, f in zip(te.cls, te.Filename)]
cfg = json.load(open(os.path.join(MD, "assistant_config.json")))
C = cfg["classes"]
te["y"] = te.cls.map({c: i for i, c in enumerate(C)})
assert te.y.notna().all() and len(te) == 1586
# split order = the order used by the training code (sorted by class folder listing, then file) is not needed here:
# we keep the official test.csv order and say so.
with Pool(4) as p:
    arrs = p.map(PR.load_one, te.path.tolist(), chunksize=16)
log("images", len(arrs))
ens = PR.GIEnsemble(MD)
mp = ens.member_probs(arrs)
P = np.mean(list(mp.values()), 0)
top1 = np.stack([v.argmax(1) for v in mp.values()], 1)
R = A.run(P, top1, cfg)
y = te.y.values.astype(int)
pred = R["top_class"]
auto = R["auto_B"] & R["members_agree"]
log("macro F1 check", f1_score(y, pred, average="macro"))

rows, gallery_idx = [], set()
patho = [c for c in cfg["pathological_classes"]]
for c in patho:
    gallery_idx |= set(np.where(y == C.index(c))[0][:2].tolist())
gallery_idx |= set(np.where(~auto)[0][:4].tolist()) | set(np.where(pred != y)[0][:4].tolist())
os.makedirs(os.path.join(W, "gallery"), exist_ok=True)
CH = 32
for s in range(0, len(arrs), CH):
    idx = list(range(s, min(s + CH, len(arrs))))
    A_ = [arrs[i] for i in idx]
    mc = X.member_cams(ens, A_, pred[idx])
    cam = X.ensemble_cam(mc)
    agr = X.member_agreement(mc)
    e, ar, pk = X.shortcut_stats(A_, cam)
    dc, dr = X.deletion_curves(ens, A_, cam, pred[idx])
    for j, i in enumerate(idx):
        rows.append({"i": i, "file": te.Filename[i], "true": C[y[i]], "pred": C[pred[i]], "correct": bool(pred[i] == y[i]),
                     "auto": bool(auto[i]), "pathology_flag": bool(R["pathology_flag_highsens"][i]),
                     "deletion_auc_cam": float(dc[j]), "deletion_auc_random": float(dr[j]),
                     "dark_energy_share": float(e[j]), "dark_area_share": float(ar[j]), "peak_in_dark": bool(pk[j]),
                     "member_agreement": float(agr[j])})
        if i in gallery_idx:
            tag = "ok" if pred[i] == y[i] else "WRONG"
            X.render(arrs[i], cam[j], [f"True: {C[y[i]]}", f"Pred: {C[pred[i]]} ({tag}) - {'AUTO' if auto[i] else 'REFER'}"]
                     ).save(os.path.join(W, "gallery", f"{i:04d}_{norm(C[y[i]])[:20].replace(' ', '_')}_{tag}.png"))
    if s % (CH * 10) == 0:
        log(f"{s + len(idx)}/{len(arrs)} done, {(time.time() - T0) / 60:.1f} min")
df = pd.DataFrame(rows)
df.to_csv(os.path.join(W, "xai_per_image.csv"), index=False)
better = (df.deletion_auc_cam < df.deletion_auc_random)
wil = wilcoxon(df.deletion_auc_cam, df.deletion_auc_random)
err = ~df.correct
summ = {
    "n_test": len(df), "macro_f1_check": float(f1_score(y, pred, average="macro")),
    "a_deletion": {"mean_auc_cam": float(df.deletion_auc_cam.mean()), "mean_auc_random": float(df.deletion_auc_random.mean()),
                   "share_cam_better": float(better.mean()), "wilcoxon_p": float(wil.pvalue),
                   "success_criterion_75pct": bool(better.mean() >= 0.75),
                   "share_cam_better_correct": float(better[df.correct].mean()), "share_cam_better_wrong": float(better[err].mean())},
    "b_shortcut": {"mean_dark_energy_share": float(df.dark_energy_share.mean()), "mean_dark_area_share": float(df.dark_area_share.mean()),
                   "energy_to_area_ratio": float(df.dark_energy_share.mean() / max(df.dark_area_share.mean(), 1e-8)),
                   "share_peak_in_dark": float(df.peak_in_dark.mean()),
                   "share_images_ratio_above_1": float((df.dark_energy_share > df.dark_area_share).mean())},
    "c_agreement": {"mean": float(df.member_agreement.mean()), "mean_correct": float(df.member_agreement[df.correct].mean()),
                    "mean_wrong": float(df.member_agreement[err].mean()),
                    "auroc_low_agreement_detects_error": float(roc_auc_score(err, -df.member_agreement))},
    "d_gallery_images": int(len(gallery_idx)), "minutes": round((time.time() - T0) / 60, 1)}
json.dump(summ, open(os.path.join(W, "xai_summary.json"), "w"), indent=2)
for f in SRC:
    os.remove(os.path.join(W, f))
shutil.rmtree(MD, ignore_errors=True)
shutil.rmtree(os.path.join(W, "__pycache__"), ignore_errors=True)
log(json.dumps(summ, indent=1))
