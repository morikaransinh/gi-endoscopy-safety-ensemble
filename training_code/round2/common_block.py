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


