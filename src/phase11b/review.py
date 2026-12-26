"""Post-hoc sensitivity summaries; no fitting or reselection."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import binomtest


p=Path(__file__).resolve().parents[2]/"results/phase11b"
r=pd.read_csv(p/"results.csv")
diff=r.multi-r.single
subsets={"all":r,"no_duplicates":r[r.overlap==0],"exclude_two_largest":r.drop(diff.nlargest(2).index),
         "at_least_two_scales":r[r.scales!="1"]}
report=[]
for key,data in subsets.items():
    d=data.multi-data.single
    draws=np.random.default_rng(529).choice(d,size=(10000,len(d))).mean(1)
    low,high=np.quantile(draws,[.025,.975])
    pvalue=binomtest((d>1e-6).sum(),(abs(d)>1e-6).sum(),.5).pvalue
    report.append(dict(group=key,count=len(data),difference=d.mean(),median=d.median(),
                       low=low,high=high,two_sided_sign_p=pvalue))
out=pd.DataFrame(report)
out.to_csv(p/"sensitivity.csv",index=False,lineterminator="\n")
print(out.round(4).to_string(index=False))
