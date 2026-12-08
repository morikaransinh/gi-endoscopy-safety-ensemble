"""Round 2 (PLAN_v4_round2.md): 12 single-model Kaggle jobs over 2 accounts (max 2 GPU jobs each).

python training_code/round2/round2_orchestrate.py      (runs until all jobs are finished and downloaded)
Log: results/round2/orchestrator.log
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "round2")
KDIR = os.path.join(ROOT, "kaggle", "round2")
os.makedirs(RES, exist_ok=True)
SCR = os.environ.get("KAGGLE_CFG_ROOT", ".")  # folder holding one kaggle.json config dir per account
ACCOUNTS = {os.environ.get("KAGGLE_USER_A", "account_a"): os.path.join(SCR, "cfg_a"),
            os.environ.get("KAGGLE_USER_B", "account_b"): os.path.join(SCR, "cfg_b")}
GV = "orvile/gastrovision-gastrointestinal-disease-detection"
HK = "kelkalot/the-hyper-kvasir-dataset"
MODELS = ["convnext_t384", "convnextv2_t384", "effnetv2s384", "eva02_s336"]
SHORT = {"convnext_t384": "cnx", "convnextv2_t384": "cnx2", "effnetv2s384": "env2", "eva02_s336": "eva"}
_S7 = [("s7", 7, False, m) for m in MODELS]
_HK = [("hk", 42, True, m) for m in MODELS]
_S24 = [("s2024", 2024, False, m) for m in MODELS]
# one HK job in the first wave so the new data-loading code is tested early
JOBS = [_S7[0], _HK[0], _S7[1], _S7[2], _S7[3], _HK[1], _HK[2], _HK[3]] + _S24
LOG = os.path.join(RES, "orchestrator.log")
STATE = os.path.join(RES, "state.json")

BODY = open(os.path.join(HERE, "train_body.py"), encoding="utf-8").read()
COMMON = open(os.path.join(HERE, "common_block.py"), encoding="utf-8").read()
DUPS = open(os.path.join(HERE, "hk_cross_duplicates.txt")).read().split()


def log(msg):
    s = time.strftime("[%Y-%m-%d %H:%M:%S] ") + msg
    print(s, flush=True)
    open(LOG, "a", encoding="utf-8").write(s + "\n")


def kg(acct, *args):
    env = dict(os.environ, KAGGLE_CONFIG_DIR=ACCOUNTS[acct])
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, env=env)
    return (r.stdout or "") + (r.stderr or "")


def slug(exp, model):
    return f"gi-r2-{exp}-{SHORT[model]}"


def build(acct, exp, seed, hk, model):
    code = (BODY.replace("__COMMON__", COMMON).replace("__RUNS__", json.dumps([model]))
            .replace('"__QUICK__"', '"0"').replace("__SEED__", str(seed))
            .replace('"__HK__"', '"1"' if hk else '"0"').replace("__HKDUPS__", repr(DUPS)))
    d = os.path.join(KDIR, slug(exp, model))
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "train.py"), "w", encoding="utf-8").write(code)
    json.dump({"id": f"{acct}/{slug(exp, model)}", "title": slug(exp, model), "code_file": "train.py",
               "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
               "enable_tpu": False, "enable_internet": True, "dataset_sources": [GV] + ([HK] if hk else []),
               "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    return d


def status(acct, s):
    out = kg(acct, "kernels", "status", f"{acct}/{s}").lower()
    for k in ("complete", "error", "cancel", "running", "queued"):
        if k in out:
            return k
    return "unknown"


def fetch(acct, s):
    env = dict(os.environ, KAGGLE_CONFIG_DIR=ACCOUNTS[acct])
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "fetch_outputs.py"), f"{acct}/{s}",
                        os.path.join(RES, s), r"\.(pt|pth)$"], capture_output=True, text=True, env=env)
    return r.returncode, (r.stdout or "")[-300:]


def main():
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}   # slug -> {"acct", "state"}
    pending = [j for j in JOBS if slug(j[0], j[3]) not in st]
    log(f"start: {len(pending)} jobs to push, {len(st)} already known")
    while True:
        # update running jobs
        for s, v in st.items():
            if v["state"] in ("pushed", "running", "queued"):
                k = status(v["acct"], s)
                if k in ("complete", "error", "cancel"):
                    rc, out = fetch(v["acct"], s)
                    v["state"] = k
                    log(f"{s} ({v['acct']}) finished: {k}; downloaded rc={rc}")
                elif k in ("running", "queued"):
                    v["state"] = k
        # push into free slots
        for acct in ACCOUNTS:
            busy = sum(1 for v in st.values() if v["acct"] == acct and v["state"] in ("pushed", "running", "queued"))
            while pending and busy < 2:
                exp, seed, hk, model = pending[0]
                s = slug(exp, model)
                out = kg(acct, "kernels", "push", "-p", build(acct, exp, seed, hk, model))
                if "successfully pushed" in out.lower():
                    st[s] = {"acct": acct, "state": "pushed"}
                    pending.pop(0)
                    busy += 1
                    log(f"pushed {s} on {acct}")
                else:
                    log(f"push {s} on {acct} failed: {out.strip()[-160:]}")
                    break
        json.dump(st, open(STATE, "w"), indent=2)
        if not pending and all(v["state"] in ("complete", "error", "cancel") for v in st.values()):
            log("ALL ROUND 2 JOBS FINISHED: " + json.dumps({s: v["state"] for s, v in st.items()}))
            return
        time.sleep(180)


if __name__ == "__main__":
    main()
