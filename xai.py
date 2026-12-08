"""Ensemble Grad-CAM for the 4-model GI ensemble, plus the measurements in PLAN_v3_xai.md.

Grad-CAM: Selvaraju et al., ICCV 2017. Each member is explained for the class the ENSEMBLE predicts.
The member maps are min-max normalised and averaged with the ensemble's 1/4 weights.
Single view (no TTA) for the CAM.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

STORE = 384


def _target_layer(name, net):
    if name.startswith("convnext"):
        return net.stages[-1]
    if name.startswith("effnet"):
        return net.bn2
    if name.startswith("eva02"):
        return net.blocks[-1]
    raise ValueError(name)


def _to_batch(tf, arrs, dev):
    return torch.stack([tf(torch.from_numpy(a).permute(2, 0, 1)) for a in arrs]).to(dev)


def _logits(net, head, x):
    f = net.forward_head(net.forward_features(x), pre_logits=True).float()
    if head is None:
        return net.get_classifier()(f).float()
    return ((f - head["mu"]) / head["sd"]) @ head["W"].T + head["b"]


@torch.no_grad()
def probs_single_view(ens, arrs, batch=32):
    """Ensemble probabilities with ONE view (used by the deletion test). Returns (N, K)."""
    out = 0
    for name, net, tf, head in ens.members:
        P = []
        for i in range(0, len(arrs), batch):
            x = _to_batch(tf, arrs[i:i + batch], ens.dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=ens.dev == "cuda"):
                P.append(torch.softmax(_logits(net, head, x), 1).float().cpu())
        out = out + torch.cat(P).numpy()
    return out / len(ens.members)


def member_cams(ens, arrs, classes, batch=16):
    """{member: (N, 384, 384) CAMs in [0,1]} for the given target classes (one per image)."""
    res = {}
    cls_all = torch.as_tensor(np.asarray(classes), dtype=torch.long)
    for name, net, tf, head in ens.members:
        layer = _target_layer(name, net)
        maps = []
        for i in range(0, len(arrs), batch):
            store = {}

            def hook(_m, _i, o):
                o.retain_grad()
                store["a"] = o

            h = layer.register_forward_hook(hook)
            try:
                x = _to_batch(tf, arrs[i:i + batch], ens.dev)
                with torch.enable_grad():
                    z = _logits(net, head, x)
                    c = cls_all[i:i + batch].to(z.device)
                    net.zero_grad(set_to_none=True)
                    z.gather(1, c[:, None]).sum().backward()
                A, G = store["a"].detach().float(), store["a"].grad.detach().float()
            finally:
                h.remove()
            if A.dim() == 3:  # ViT tokens (B, N, C) -> (B, C, gh, gw)
                p = getattr(net, "num_prefix_tokens", 1)
                A, G = A[:, p:], G[:, p:]
                g = int(math.isqrt(A.shape[1]))
                A = A.reshape(A.shape[0], g, g, -1).permute(0, 3, 1, 2)
                G = G.reshape(G.shape[0], g, g, -1).permute(0, 3, 1, 2)
            cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=(STORE, STORE), mode="bilinear", align_corners=False)[:, 0]
            mn = cam.flatten(1).min(1)[0][:, None, None]
            mx = cam.flatten(1).max(1)[0][:, None, None]
            maps.append(((cam - mn) / (mx - mn + 1e-8)).cpu().numpy().astype(np.float32))
        res[name] = np.concatenate(maps)
    return res


def ensemble_cam(mcams):
    return np.mean(list(mcams.values()), 0)


# ---------------------------------------------------------------- measurements
def deletion_curves(ens, arrs, cams, classes, steps=10, seed=0):
    """Return (auc_cam, auc_rand), each (N,): mean prob of the predicted class over 0..90% pixels removed."""
    rng = np.random.default_rng(seed)
    auc_c, auc_r = [], []
    for a, cam, c in zip(arrs, cams, classes):
        flat = a.reshape(-1, 3)
        mean = flat.mean(0).astype(a.dtype)
        orders = {"cam": np.argsort(-cam.reshape(-1), kind="stable"), "rand": rng.permutation(flat.shape[0])}
        batch, n = [], flat.shape[0]
        for key in ("cam", "rand"):
            for k in range(steps):
                b = flat.copy()
                b[orders[key][: int(n * k / steps)]] = mean
                batch.append(b.reshape(a.shape))
        p = probs_single_view(ens, batch)[:, c]
        auc_c.append(p[:steps].mean())
        auc_r.append(p[steps:].mean())
    return np.array(auc_c), np.array(auc_r)


def dark_mask(a, thr=20):
    return a.max(2) < thr


def shortcut_stats(arrs, cams):
    e, ar, peak = [], [], []
    for a, cam in zip(arrs, cams):
        d = dark_mask(a)
        e.append(cam[d].sum() / (cam.sum() + 1e-8))
        ar.append(d.mean())
        peak.append(d.reshape(-1)[cam.reshape(-1).argmax()])
    return np.array(e), np.array(ar), np.array(peak)


def member_agreement(mcams, step=4):
    names = list(mcams)
    N = len(mcams[names[0]])
    out = np.zeros(N)
    for i in range(N):
        v = [mcams[n][i][::step, ::step].reshape(-1) for n in names]
        cs = [np.corrcoef(v[a], v[b])[0, 1] for a in range(len(v)) for b in range(a + 1, len(v))]
        out[i] = np.nanmean(cs)
    return out


# ---------------------------------------------------------------- rendering
def _jet(x):
    x = np.clip(x, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def render(a, cam, lines, alpha=0.45):
    """Return a PIL image: preprocessed image | Grad-CAM overlay, with text lines below."""
    over = (a * (1 - alpha) + _jet(cam) * alpha).astype(np.uint8)
    W, H = a.shape[1] * 2 + 10, a.shape[0] + 18 * len(lines) + 10
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(Image.fromarray(a), (0, 0))
    canvas.paste(Image.fromarray(over), (a.shape[1] + 10, 0))
    d = ImageDraw.Draw(canvas)
    for j, t in enumerate(lines):
        d.text((5, a.shape[0] + 5 + 18 * j), t, fill=(0, 0, 0))
    return canvas
