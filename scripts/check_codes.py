import sys; sys.path.insert(0,"scripts")
import pandas as pd; from common import *
o={}
for k in ("nrw2023","nrw2024","nrw2025","nrw2026","bb2026"):
    d=pd.read_csv(f"data/proc/codes_{k}.csv"); d["c"]=d.code.map(cls); o[k]=d.groupby("c")["size"].sum()
t=pd.DataFrame(o); t.index=[(["left out"]+CLASSES)[i+1] for i in t.index]; print(t)
a=pd.concat([pd.read_csv(f"data/proc/codes_{k}.csv") for k in o]); n=a[a.code.isin(CODE)].groupby("code").name.agg(lambda s:" / ".join(sorted({x[:24] for x in s})))
for c,x in n.items(): print(c,CLASSES[CODE[c]],"|",x)
print("other:",a[a.code.map(cls)==10].groupby(["code"]).agg(n=("size","sum"),name=("name","first")).sort_values("n",ascending=False).head(14).to_string(header=False))
