"""Build kaggle/gi-xai/xai_run.py (self-contained) + kernel-metadata.json.   python analysis/build_xai_kernel.py"""
import json, os

KAGGLE_USER = os.environ.get('KAGGLE_USER', 'your-kaggle-username')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = {f: open(os.path.join(ROOT, f), encoding="utf-8").read() for f in ("predict.py", "assistant.py", "xai.py")}
acfg = json.load(open(os.path.join(ROOT, "model", "assistant_config.json")))
body = open(os.path.join(ROOT, "analysis", "xai_run_body.py"), encoding="utf-8").read()
code = body.replace("__SRC__", repr(src)).replace("__ACFG__", repr(acfg))
d = os.path.join(ROOT, "kaggle", "gi-xai")
os.makedirs(d, exist_ok=True)
open(os.path.join(d, "xai_run.py"), "w", encoding="utf-8").write(code)
json.dump({"id": KAGGLE_USER + "/gi-xai", "title": "gi-xai", "code_file": "xai_run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": ["orvile/gastrovision-gastrointestinal-disease-detection"], "competition_sources": [],
           "kernel_sources": [KAGGLE_USER + "/gi-bl-export"], "model_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
print("built", d)
