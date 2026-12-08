"""GI endoscopy classifier (22 GastroVision classes): our 4-model ensemble.

Members: ConvNeXt-T (384 px), ConvNeXtV2-T (384 px), EfficientNetV2-S (384 px), EVA02-S (336 px).
Each one gives 4-view TTA probabilities, and the ensemble averages them.

Usage:
    python predict.py image1.jpg [image2.jpg ...]          (uses ./model)
    python predict.py --model_dir path/to/model img.jpg

Needs: torch, timm>=1.0, torchvision, pillow, numpy. Runs on CPU or GPU.
"""
import argparse, json, os, sys

import numpy as np
import torch
import timm
import torchvision.transforms.v2 as T
from PIL import Image

STORE = 384
PATCH_TOP, PATCH_RIGHT = 158 / 256, 101 / 256


def crop_box(img):
    """Remove the black frame around the endoscopic image."""
    g = img.mean(2)
    bright = g > 25
    cols = np.where(bright.mean(0) > 0.25)[0]
    rows = np.where(bright.mean(1) > 0.25)[0]
    h, w = g.shape
    if len(cols) < w * 0.3 or len(rows) < h * 0.3:
        return 0, 0, w, h
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def load_one(path):
    """The same preprocessing as in training: crop the frame, resize to 384, black out the lower-left box."""
    raw = np.asarray(Image.open(path).convert("RGB"))
    x0, y0, x1, y1 = crop_box(raw)
    out = np.asarray(Image.fromarray(raw[y0:y1, x0:x1]).resize((STORE, STORE), Image.BILINEAR)).copy()
    out[int(PATCH_TOP * STORE):, :int(np.ceil(PATCH_RIGHT * STORE))] = 0
    return out


class GIEnsemble:
    def __init__(self, model_dir, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.classes = self.cfg["classes"]
        self.members = []
        for m in self.cfg["members"]:
            net = timm.create_model(m["timm_id"], pretrained=False, num_classes=len(self.classes))
            sd = torch.load(os.path.join(model_dir, m["weights_file"]), map_location="cpu")
            net.load_state_dict({k: v.float() for k, v in sd.items()})
            net.eval().to(self.dev)
            tf = T.Compose([T.Resize((m["size"], m["size"]), antialias=True),
                            T.ToDtype(torch.float32, scale=True), T.Normalize(m["mean"], m["std"])])
            head = None
            if m["head_file"]:
                h = torch.load(os.path.join(model_dir, m["head_file"]), map_location="cpu")
                head = {k: v.float().to(self.dev) for k, v in h.items()}
            self.members.append((m["name"], net, tf, head))

    @torch.no_grad()
    def member_probs(self, arrs, batch=16):
        """{member name: probabilities (N, 22)} for a list of preprocessed uint8 arrays (384x384x3)."""
        out = {}
        for name, net, tf, head in self.members:
            P = []
            for i in range(0, len(arrs), batch):
                xb = torch.stack([tf(torch.from_numpy(a).permute(2, 0, 1)) for a in arrs[i:i + batch]]).to(self.dev)
                views = (xb, xb.flip(3), xb.flip(2), torch.rot90(xb, 1, [2, 3]))
                pr, ft = 0, 0
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.dev == "cuda"):
                    for v in views:
                        f = net.forward_head(net.forward_features(v), pre_logits=True).float()
                        ft = ft + f
                        pr = pr + torch.softmax(net.get_classifier()(f).float(), 1)
                if head is None:            # end-to-end classifier: average of per-view softmax
                    p = pr / len(views)
                else:                       # balanced (RUS) linear head on standardised mean features
                    z = (ft / len(views) - head["mu"]) / head["sd"]
                    p = torch.softmax(z @ head["W"].T + head["b"], 1)
                P.append(p.float().cpu())
            out[name] = torch.cat(P).numpy()
        return out

    def predict_arrays(self, arrs):
        mp = self.member_probs(arrs)
        return np.mean(list(mp.values()), 0)

    def predict_files(self, paths):
        return self.predict_arrays([load_one(p) for p in paths])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    ens = GIEnsemble(a.model_dir)
    P = ens.predict_files(a.images)
    for path, p in zip(a.images, P):
        order = np.argsort(-p)[:a.top]
        print(os.path.basename(path) + ": " + ", ".join(f"{ens.classes[i]} {p[i]:.3f}" for i in order))


if __name__ == "__main__":
    main()
