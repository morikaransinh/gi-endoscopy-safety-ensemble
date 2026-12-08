"""Baseline study R1-R4: fine-tune strong backbones on the OFFICIAL GastroVision split (22 classes).

Recipe fixed in PLAN.md before any run. Test split is only reported, never used for a choice.
Outputs (OUT): bl_results.csv (val + test metrics per model/weights/head), probs_<model>.npz
(val/test probabilities per weights/head, for local ensembling), split_used.csv, log.txt.
"""
import os, glob, json, time, warnings, io, urllib.request
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T
import timm
from PIL import Image
from sklearn.metrics import matthews_corrcoef, f1_score
from sklearn.neighbors import NearestNeighbors
from imblearn.under_sampling import RandomUnderSampler, EditedNearestNeighbours, TomekLinks
from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTETomek, SMOTEENN

warnings.filterwarnings("ignore")
RUNS = ["convnextv2_t384", "convnext_t384"]
QUICK = "0" == "1"
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "bl_out"
IN = os.environ.get("BL_IN", "/kaggle/input" if os.path.isdir("/kaggle/input") else "bl_in")
os.makedirs(OUT, exist_ok=True)
SEED = 42
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAM = 1e-4
STORE = 384
EPOCHS = 2 if QUICK else 40
SWA_FROM = 1 if QUICK else 30
WARM = 1 if QUICK else 2
BATCH = 8 if QUICK else 32
WD = 0.05
MIXUP_ALPHA, MIXUP_P, LS, W_CAP = 0.1, 0.5, 0.1, 10.0
NW = 0 if os.name == "nt" else 4
TIME_BUDGET = 11.4 * 3600
CFG = {  # name -> (timm id, input size, lr)
    "convnext_t384": ("convnext_tiny.in12k_ft_in1k_384", 384, 1.5e-4),
    "convnextv2_t384": ("convnextv2_tiny.fcmae_ft_in22k_in1k_384", 384, 1.5e-4),
    "effnetv2s384": ("tf_efficientnetv2_s.in21k_ft_in1k", 384, 1.5e-4),
    "eva02_s336": ("eva02_small_patch14_336.mim_in22k_ft_in1k", 336, 5e-5),
    "quick_resnet18": ("resnet18.a1_in1k", 64, 1e-3),
}
HEAD_METHODS = ["none", "class_weight", "ros", "rus", "hybrid", "smote", "smote_enn"]
SPLIT_URL = "https://raw.githubusercontent.com/DebeshJha/GastroVision/main/Split/{}.csv"
T0 = time.time()
_log = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")


def log(*a):
    s = time.strftime("[%H:%M:%S] ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    _log.write(s + "\n")
    _log.flush()


# ==== COMMON START
# ---------------------------------------------------------------- sampling
def knn(k):
    return NearestNeighbors(n_neighbors=k + 1, n_jobs=-1)


def resample(method, X, y, Xaug, rng, K):
    """Return (X, y, class_weight or None). Applied to a TRAINING set only."""
    counts = np.bincount(y, minlength=K)
    present = counts > 0
    minc = counts[present].min()
    k = int(max(1, min(5, minc - 1)))
    rs = int(rng.integers(1 << 30))
    if method == "none":
        return X, y, None
    if method == "class_weight":
        w = np.zeros(len(counts))
        w[present] = len(y) / (present.sum() * counts[present])
        return X, y, w
    if method == "rus":
        return (*RandomUnderSampler(random_state=rs).fit_resample(X, y), None)
    if method == "ros":
        return (*RandomOverSampler(random_state=rs).fit_resample(X, y), None)
    if method == "smote":
        return (*SMOTE(k_neighbors=knn(k), random_state=rs).fit_resample(X, y), None)
    if method == "bsmote":
        return (*BorderlineSMOTE(k_neighbors=knn(k), m_neighbors=NearestNeighbors(n_neighbors=11, n_jobs=-1),
                                 random_state=rs).fit_resample(X, y), None)
    if method == "adasyn":
        return (*ADASYN(n_neighbors=knn(k), random_state=rs).fit_resample(X, y), None)
    if method == "smote_tomek":
        return (*SMOTETomek(smote=SMOTE(k_neighbors=knn(k), random_state=rs), tomek=TomekLinks(n_jobs=-1),
                            random_state=rs).fit_resample(X, y), None)
    if method == "smote_enn":
        return (*SMOTEENN(smote=SMOTE(k_neighbors=knn(k), random_state=rs),
                          enn=EditedNearestNeighbours(n_jobs=-1), random_state=rs).fit_resample(X, y), None)
    if method == "hybrid":
        med = int(np.median(counts[present]))
        down = {c: med for c in np.where(counts > med)[0]}
        X1, y1 = RandomUnderSampler(sampling_strategy=down, random_state=rs).fit_resample(X, y)
        up = {c: med for c in np.where((counts < med) & present)[0]}
        if up:
            X1, y1 = SMOTE(sampling_strategy=up, k_neighbors=knn(k), random_state=rs).fit_resample(X1, y1)
        return X1, y1, None
    if method == "augos":
        target = counts.max()
        Xs, ys = [X], [y]
        for c in np.where(present & (counts < target))[0]:
            need = target - counts[c]
            pool = Xaug[y == c].reshape(-1, X.shape[1])            # real augmented copies of class c
            if need <= len(pool):
                pick = rng.choice(len(pool), need, replace=False)
            else:
                pick = np.concatenate([np.arange(len(pool)), rng.choice(len(pool), need - len(pool), replace=True)])
            Xs.append(pool[pick]); ys.append(np.full(need, c))
        return np.concatenate(Xs), np.concatenate(ys), None
    raise ValueError(method)


# ---------------------------------------------------------------- classifiers (GPU)
def fit_predict(clf, Xtr, ytr, Xte, K, cw, seed):
    torch.manual_seed(seed)
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr, dtype=np.float32)).to(DEV)
    yt = torch.from_numpy(ytr.astype(np.int64)).to(DEV)
    Xe = torch.from_numpy(np.ascontiguousarray(Xte, dtype=np.float32)).to(DEV)
    w = torch.tensor(cw, dtype=torch.float32, device=DEV) if cw is not None else None
    D = Xt.shape[1]
    if clf == "linear":
        lin = nn.Linear(D, K).to(DEV)
        nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=300, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-6, tolerance_change=1e-9)

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lin(Xt), yt, weight=w) + LAM * (lin.weight ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            return torch.softmax(lin(Xe), 1).cpu().numpy()
    if clf == "mlp":
        net = nn.Sequential(nn.Linear(D, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, K)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        n, bs, epochs = len(Xt), 256, 40
        steps = epochs * ((n + bs - 1) // bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
        g = torch.Generator(device="cpu").manual_seed(seed)
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g).to(DEV)
            for s in range(0, n, bs):
                b = perm[s:s + bs]
                loss = F.cross_entropy(net(Xt[b]), yt[b], weight=w)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            return torch.softmax(net(Xe), 1).cpu().numpy()
    raise ValueError(clf)


# ---------------------------------------------------------------- metrics
def metrics(y, p, K, minority, patho):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(float)
    tp = np.diag(cm)
    sup, pred = cm.sum(1), cm.sum(0)
    rec = np.divide(tp, sup, out=np.full(K, np.nan), where=sup > 0)
    prec = np.divide(tp, pred, out=np.zeros(K), where=pred > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    m = sup > 0
    return {"macro_f1": float(f1[m].mean()), "balanced_acc": float(np.nanmean(rec[m])),
            "mcc": float(matthews_corrcoef(y, p)), "accuracy": float(tp.sum() / cm.sum()),
            "minority_recall": float(np.nanmean(rec[minority & m])) if (minority & m).any() else np.nan,
            "patho_recall": float(np.nanmean(rec[patho & m])) if (patho & m).any() else np.nan}, rec


def boot_f1(y, p, K, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        cm = np.bincount(y[i] * K + p[i], minlength=K * K).reshape(K, K).astype(float)
        tp, sup, pr = np.diag(cm), cm.sum(1), cm.sum(0)
        rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
        prec = np.divide(tp, pr, out=np.zeros(K), where=pr > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
        out.append(f1[sup > 0].mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def standardize(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-6] = 1.0
    return [(a - mu) / sd for a in (Xtr, *others)]





# ------------------------------------------------------------------ data
def crop_box(img):
    g = img.mean(2)
    bright = g > 25
    cols = np.where(bright.mean(0) > 0.25)[0]
    rows = np.where(bright.mean(1) > 0.25)[0]
    h, w = g.shape
    if len(cols) < w * 0.3 or len(rows) < h * 0.3:
        return 0, 0, w, h
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


PATCH_TOP, PATCH_RIGHT = 158 / 256, 101 / 256      # same relative box as the dataset study


def load_one(path):
    raw = np.asarray(Image.open(path).convert("RGB"))
    x0, y0, x1, y1 = crop_box(raw)
    out = np.asarray(Image.fromarray(raw[y0:y1, x0:x1]).resize((STORE, STORE), Image.BILINEAR)).copy()
    out[int(PATCH_TOP * STORE):, :int(np.ceil(PATCH_RIGHT * STORE))] = 0
    return out


def norm_cls(s):
    return s.replace("'", "").strip()


def build_split():
    hits = [os.path.dirname(h) for h in glob.glob(os.path.join(IN, "**", "Colon polyps"), recursive=True)
            if os.path.isdir(h)]
    assert hits, "GastroVision class folders not found"
    root = hits[0]
    files = pd.DataFrame([{"path": f, "cls": norm_cls(d), "fn": os.path.basename(f)}
                          for d in sorted(os.listdir(root)) for f in glob.glob(os.path.join(root, d, "*"))
                          if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    parts = []
    for s in ("train", "validate", "test"):
        try:
            df = pd.read_csv(io.BytesIO(urllib.request.urlopen(SPLIT_URL.format(s), timeout=60).read()))
        except Exception as e:
            if not QUICK:
                raise
            log("split download failed in QUICK mode, using random split:", e)
            return quick_split(files)
        df["cls"] = df.Class.map(norm_cls)
        parts.append(df.assign(split=s))
    sp = pd.concat(parts)
    m = sp.merge(files, left_on=["cls", "Filename"], right_on=["cls", "fn"], how="left")
    miss = m.path.isna().sum()
    log(f"official split rows {len(sp)}, matched {len(sp) - miss}, missing {miss}")
    if QUICK and miss == len(sp):
        return quick_split(files)
    assert miss == 0, "official split images missing"
    return m[["path", "cls", "Filename", "split"]].reset_index(drop=True)


def quick_split(files):
    rng = np.random.default_rng(SEED)
    f = files.copy()
    f["split"] = rng.choice(["train", "validate", "test"], len(f), p=[0.6, 0.2, 0.2])
    f["Filename"] = f.fn
    return f[["path", "cls", "Filename", "split"]].reset_index(drop=True)


class ArrDS(Dataset):
    def __init__(self, X, idx, y, tf):
        self.X, self.idx, self.y, self.tf = X, idx, y, tf

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        x = torch.from_numpy(self.X[self.idx[k]]).permute(2, 0, 1)
        return self.tf(x), int(self.y[k])


def make_tfs(size, mean, std):
    train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.85, 1.18), antialias=True),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(45),
        T.ColorJitter(0.2, 0.2, 0.1, 0.02),
        T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)])
    evalt = T.Compose([T.Resize((size, size), antialias=True), T.ToDtype(torch.float32, scale=True),
                       T.Normalize(mean, std)])
    return train, evalt


@torch.no_grad()
def predict(model, X, idx, tf, tta=True):
    """(probabilities, pre-logit features), averaged over 4 views when tta (orig, hflip, vflip, rot90)."""
    model.eval()
    dl = DataLoader(ArrDS(X, idx, np.zeros(len(idx), int), tf), batch_size=64, shuffle=False, num_workers=NW)
    P, Fs = [], []
    for xb, _ in dl:
        xb = xb.to(DEV, non_blocking=True)
        views = (xb, xb.flip(3), xb.flip(2), torch.rot90(xb, 1, [2, 3])) if tta else (xb,)
        pr, ft = 0, 0
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            for v in views:
                f = model.forward_head(model.forward_features(v), pre_logits=True).float()
                ft = ft + f
                pr = pr + torch.softmax(model.get_classifier()(f).float(), 1)
        P.append((pr / len(views)).cpu()); Fs.append((ft / len(views)).cpu())
    return torch.cat(P).numpy(), torch.cat(Fs).numpy()


def update_bn(model, X, idx, tf):
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    model.train()
    dl = DataLoader(ArrDS(X, idx, np.zeros(len(idx), int), tf), batch_size=BATCH, shuffle=True, num_workers=NW)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        for xb, _ in dl:
            model(xb.to(DEV))
    model.eval()


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    sp = build_split()
    if QUICK:
        sp = sp.groupby("split", group_keys=False).apply(lambda d: d.sample(min(len(d), 60), random_state=SEED))
        sp = sp.reset_index(drop=True)
    classes = sorted(sp.cls.unique())
    K = len(classes)
    cid = {c: i for i, c in enumerate(classes)}
    y = sp.cls.map(cid).values
    tr, va, te = (np.where(sp.split.values == s)[0] for s in ("train", "validate", "test"))
    sp.to_csv(os.path.join(OUT, "split_used.csv"), index=False)
    t = time.time()
    with Pool(4) as pool:
        X = np.stack(pool.map(load_one, sp.path.tolist(), chunksize=16))
    log(f"K={K}; train {len(tr)} val {len(va)} test {len(te)}; images loaded {X.shape} in {time.time() - t:.0f}s")
    counts = np.bincount(y[tr], minlength=K)
    minority = counts <= np.percentile(counts, 100 / 3)
    patho_names = {"Barretts esophagus", "Blood in lumen", "Colon diverticula", "Colon polyps", "Colorectal cancer",
                   "Esophagitis", "Gastric polyps", "Mucosal inflammation large bowel"}
    patho = np.array([c in patho_names for c in classes])
    cw = torch.tensor([min(counts.sum() / (K * max(c, 1)), W_CAP) for c in counts], dtype=torch.float32, device=DEV)
    rows = []
    for run in RUNS:
        if time.time() - T0 > TIME_BUDGET - 5400:
            log("time budget: skipping", run); continue
        tid, size, lr = CFG[run]
        torch.manual_seed(SEED); np.random.seed(SEED)
        model = timm.create_model(tid, pretrained=True, num_classes=K).to(DEV)
        dcfg = model.pretrained_cfg
        train_tf, eval_tf = make_tfs(size, dcfg["mean"], dcfg["std"])
        dl = DataLoader(ArrDS(X, tr, y[tr], train_tf), batch_size=BATCH, shuffle=True, num_workers=NW,
                        drop_last=True, pin_memory=True, generator=torch.Generator().manual_seed(SEED))
        steps = len(dl) if not QUICK else min(5, len(dl))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
        total, warm = EPOCHS * steps, WARM * steps
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))))
        scaler = torch.cuda.amp.GradScaler(enabled=DEV == "cuda")
        rng = np.random.default_rng(SEED)
        best, best_ep, hist, swa, n_swa = -1, -1, [], None, 0
        t_m = time.time()
        for ep in range(EPOCHS):
            model.train()
            tl, nb = 0.0, 0
            for b, (xb, yb) in enumerate(dl):
                if b >= steps:
                    break
                xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    if rng.random() < MIXUP_P:
                        lam = float(rng.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                        perm = torch.randperm(xb.size(0), device=xb.device)
                        out = model(lam * xb + (1 - lam) * xb[perm]).float()
                        loss = lam * F.cross_entropy(out, yb, weight=cw, label_smoothing=LS) + \
                            (1 - lam) * F.cross_entropy(out, yb[perm], weight=cw, label_smoothing=LS)
                    else:
                        loss = F.cross_entropy(model(xb).float(), yb, weight=cw, label_smoothing=LS)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update(); sched.step()
                tl += loss.item(); nb += 1
            if ep >= SWA_FROM:
                sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
                if swa is None:
                    swa = sd
                else:
                    for k in swa:
                        if swa[k].is_floating_point():
                            swa[k] += (sd[k] - swa[k]) / (n_swa + 1)
                        else:
                            swa[k] = sd[k]
                n_swa += 1
            pv, _ = predict(model, X, va, eval_tf, tta=False)
            f1 = f1_score(y[va], pv.argmax(1), labels=list(range(K)), average="macro", zero_division=0)
            hist.append({"run": run, "epoch": ep, "train_loss": tl / max(nb, 1), "val_macro_f1": f1})
            log(f"[{run}] ep {ep:2d} loss {tl / max(nb, 1):.4f} val macroF1 {f1:.4f} ({(time.time() - t_m) / 60:.1f} min)")
            if f1 > best:
                best, best_ep = f1, ep
                torch.save({k: v.half() for k, v in model.state_dict().items()}, os.path.join(OUT, f"{run}_best.pt"))
        pd.DataFrame(hist).to_csv(os.path.join(OUT, f"{run}_history.csv"), index=False)
        train_minutes = (time.time() - t_m) / 60
        probs = {}
        for wname in ("best", "swa"):
            if wname == "best":
                sd = torch.load(os.path.join(OUT, f"{run}_best.pt"), map_location=DEV)
                model.load_state_dict({k: v.float() for k, v in sd.items()})
            else:
                model.load_state_dict({k: v.to(DEV) for k, v in swa.items()})
                update_bn(model, X, tr, train_tf)
                torch.save({k: v.half() for k, v in model.state_dict().items()}, os.path.join(OUT, f"{run}_swa.pt"))
            pv, fv = predict(model, X, va, eval_tf)
            pt, ft = predict(model, X, te, eval_tf)
            _, ftr0 = predict(model, X, tr, eval_tf, tta=False)
            torch.manual_seed(SEED)
            _, ftr1 = predict(model, X, tr, train_tf, tta=False)
            _, ftr2 = predict(model, X, tr, train_tf, tta=False)
            heads = {"end_to_end": (pv, pt)}
            mu, sdv = ftr0.mean(0), ftr0.std(0)
            sdv[sdv < 1e-6] = 1.0
            Z = lambda a: (a - mu) / sdv
            Xaug = np.stack([Z(ftr1), Z(ftr2)], 1)
            for hm in HEAD_METHODS:
                try:
                    Xr, yr, hcw = resample(hm, Z(ftr0), y[tr], Xaug, np.random.default_rng(SEED), K)
                except Exception as e:
                    log(f"[{run}|{wname}] head {hm} failed: {e!r}"); continue
                P = fit_predict("linear", Xr, yr, np.concatenate([Z(fv), Z(ft)]), K, hcw, SEED)
                heads[f"head_{hm}"] = (P[:len(va)], P[len(va):])
            for hname, (a, b) in heads.items():
                probs[f"{wname}|{hname}|val"] = a.astype(np.float32)
                probs[f"{wname}|{hname}|test"] = b.astype(np.float32)
                mv = metrics(y[va], a.argmax(1), K, minority, patho)[0]
                mt = metrics(y[te], b.argmax(1), K, minority, patho)[0]
                mt["macro_f1_ci"] = boot_f1(y[te], b.argmax(1), K)
                rows.append({"run": run, "timm": tid, "size": size, "weights": wname, "head": hname,
                             "best_epoch": best_ep, "train_minutes": round(train_minutes, 1),
                             "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                             **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()}})
                log(f"[{run}|{wname}] {hname:16s} val F1 {mv['macro_f1']:.4f} | test F1 {mt['macro_f1']:.4f} "
                    f"acc {mt['accuracy']:.4f} MCC {mt['mcc']:.4f}")
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "bl_results.csv"), index=False)
        np.savez_compressed(os.path.join(OUT, f"probs_{run}.npz"), y_val=y[va], y_test=y[te],
                            classes=np.array(classes), **probs)
        del model, swa
        torch.cuda.empty_cache()
    json.dump({"runs": RUNS, "classes": classes, "train_counts": counts.tolist(), "quick": QUICK,
               "minutes": round((time.time() - T0) / 60, 1)}, open(os.path.join(OUT, "bl_report.json"), "w"), indent=2)
    log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
