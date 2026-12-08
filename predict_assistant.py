"""Safety-first GI endoscopy assistant: the ensemble plus the Round 1 safety layer.

For each image it reports:
  - the top class and its calibrated confidence
  - AUTO (confident; 80%-coverage operating point) or REFER TO DOCTOR
  - whether the 4 models agree
  - "POSSIBLE PATHOLOGY" flag (high-sensitivity triage, ~95% sensitivity on validation)
  - a 90% conformal set: the classes that together contain the true class ~90% of the time

Usage:
    python predict_assistant.py image1.jpg [image2.jpg ...]

Research prototype. Not a medical device and not for clinical use (see README, "Known weaknesses").
"""
import argparse, json, os

import numpy as np

import assistant as A
from predict import GIEnsemble, load_one

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model_dir", default=os.path.join(HERE, "model"))
    ap.add_argument("--cam", default=None, help="folder to save ensemble Grad-CAM overlays (PNG)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model_dir, "assistant_config.json")))
    ens = GIEnsemble(a.model_dir)
    arrs = [load_one(p) for p in a.images]
    mp = ens.member_probs(arrs)
    P = np.mean(list(mp.values()), 0)
    top1 = np.stack([v.argmax(1) for v in mp.values()], 1)
    R = A.run(P, top1, cfg)
    C = cfg["classes"]
    for i, path in enumerate(a.images):
        decision = "AUTO" if R["auto_B"][i] and R["members_agree"][i] else "REFER TO DOCTOR"
        why = []
        if not R["auto_B"][i]:
            why.append("low confidence")
        if not R["members_agree"][i]:
            why.append("models disagree")
        cset = [C[k] for k in np.where(R["conformal_set_90"][i])[0]]
        print(f"\n{os.path.basename(path)}")
        print(f"  prediction       : {C[R['top_class'][i]]} (confidence {R['confidence'][i]:.2f})")
        print(f"  decision         : {decision}" + (f" ({', '.join(why)})" if why else ""))
        print(f"  pathology flag   : {'POSSIBLE PATHOLOGY - doctor review' if R['pathology_flag_highsens'][i] else 'no'}"
              f" (score {R['pathology_score'][i]:.2f})")
        print(f"  90% possible set : {', '.join(cset) if cset else '(empty)'}")
    if a.cam:
        import xai
        os.makedirs(a.cam, exist_ok=True)
        cams = xai.ensemble_cam(xai.member_cams(ens, arrs, R["top_class"]))
        for i, path in enumerate(a.images):
            decision = "AUTO" if R["auto_B"][i] and R["members_agree"][i] else "REFER TO DOCTOR"
            lines = [f"Prediction: {C[R['top_class'][i]]} (conf {R['confidence'][i]:.2f}) - {decision}",
                     f"Pathology flag: {'YES' if R['pathology_flag_highsens'][i] else 'no'}"
                     "   |   Grad-CAM shows where the model looked, not why."]
            out = os.path.join(a.cam, os.path.splitext(os.path.basename(path))[0] + "_gradcam.png")
            xai.render(arrs[i], cams[i], lines).save(out)
            print(f"  saved Grad-CAM -> {out}")


if __name__ == "__main__":
    main()
