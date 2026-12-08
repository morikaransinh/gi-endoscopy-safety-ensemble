import numpy as np, pandas as pd, glob, os
from sklearn.metrics import f1_score, matthews_corrcoef
R="results"
runs={"convnext_t384":("swa","end_to_end")}
import json; d=json.load(open("report/decision.json"))
pt=[];yt=None
for r,c in d["per_model_choice"].items():
    f=glob.glob(f"{R}/gi-bl-*/probs_{r}.npz")[0]; z=np.load(f,allow_pickle=True)
    pt.append(z[f"{c['weights']}|{c['head']}|test"]); yt=z["y_test"]; classes=list(z["classes"])
ours=np.mean(pt,0).argmax(1)
sp=pd.read_csv(glob.glob(f"{R}/gi-bl-a/split_used.csv")[0]); te=sp[sp.split=="test"].reset_index(drop=True)
print(te.columns.tolist(), len(te))
z=np.load(f"{R}/gi-bl-repro/repro_test_predictions.npz",allow_pickle=True)
print(z["files"][:3], list(z["classes"])[:3], classes[:3])
rf=[os.path.basename(str(x)) for x in z["files"]]; rc=[os.path.basename(os.path.dirname(str(x))) for x in z["files"]]
norm=lambda s:s.replace("'","").strip()
rmap={(norm(c),f):(p,t) for c,f,p,t in zip(rc,rf,z["preds"],z["targets"])}
rcls=[norm(str(c)) for c in z["classes"]]; ocls=[norm(c) for c in classes]
keys=[(norm(c),f) for c,f in zip(te.cls,te.Filename)]
miss=[k for k in keys if k not in rmap]; print("missing",len(miss))
rep=np.array([ocls.index(rcls[rmap[k][0]]) for k in keys]); rt=np.array([ocls.index(rcls[rmap[k][1]]) for k in keys])
print("targets agree",(rt==yt).mean())
K=len(classes);L=list(range(K))
def m(y,p):return f1_score(y,p,labels=L,average="macro",zero_division=0),(y==p).mean(),matthews_corrcoef(y,p)
print("ours",m(yt,ours),"repro",m(yt,rep))
rng=np.random.default_rng(0);D=[]
for _ in range(2000):
    i=rng.integers(0,len(yt),len(yt)); a=m(yt[i],ours[i]); b=m(yt[i],rep[i]); D.append(np.subtract(a,b))
D=np.array(D)
for j,n in enumerate(["macroF1","acc","mcc"]):
    print(n,"diff",round(np.mean(D[:,j]),4),"CI",np.percentile(D[:,j],[2.5,97.5]).round(4),"P(ours>repro)",(D[:,j]>0).mean())
