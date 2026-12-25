"""Render paired differences, retaining ties and negative results."""
from sources import OUT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

font = next((f for f in ("Malgun Gothic","AppleGothic","Noto Sans CJK KR","NanumGothic")
             if f in {p.name for p in font_manager.fontManager.ttflist}),None)
if font is None:
    raise RuntimeError("Install a Korean font listed in chart.py before rendering")
plt.rcParams.update({"font.family":font,"axes.unicode_minus":False,"font.size":11})
ink,gray,teal,red,light = "#112D43","#536B7D","#007969","#AF492D","#DFE9EE"
s = pd.read_csv(OUT/"datasets.csv").query("sample=='extra'").copy()
s["delta"] = 100*(s.leave_one-s.corrected)
s = s.sort_values("delta",ascending=False,kind="stable")
c = pd.read_csv(OUT/"comparison.csv").query("sample=='extra' and method=='leave_one'")
fig = plt.figure(figsize=(12,6.7),facecolor="white")
def title(x,y,label,size,color=ink,bold=True):
    fig.text(x,y,label,fontsize=size,color=color,weight="bold" if bold else "normal")
title(.035,.91,"새 신호 8종에서 변환을 고르는 기준을 바꿨을 때",20)
title(.035,.85,"최근접 중심 분류기의 균형 정확도 차이  ·  단위 %p  ·  양수이면 자기 제외 방식이 더 정확함",12,gray,False)
left = fig.add_axes([.185,.16,.36,.56])
right = fig.add_axes([.691,.16,.264,.56])
title(.035,.766,"분리도 기준 대비  ·  4승 3무 1패",14)
title(.593,.766,"기준별 평균 차이와 95% 구간",14)
for ax in (left,right):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both",colors=gray,length=0,pad=8)
    ax.xaxis.grid(True,color=light)
    ax.axvline(0,color="#8196A3",lw=1.3,zorder=1)
    ax.set_axisbelow(True)
left.set(xlim=(-2.5,13.5),xticks=[0,5,10],ylim=(7.6,-.6),yticks=range(8),yticklabels=s.dataset)
for i,d in enumerate(s.delta):
    color = teal if d>0 else (red if d<0 else gray)
    left.barh(i,d,height=.42,color=color)
    if abs(d)<1e-9:
        left.scatter(0,i,s=26,color=color)
    left.text(d+(.36 if d>=0 else -.2),i,format(d,"+.2f") if d!=0 else "0",
              color=color,ha="right" if d<0 else "left",
              va="center",weight="bold",fontsize=10)
right.set(xlim=(-3,21),xticks=[0,5,10,15,20],ylim=(2.55,-.65),yticks=[0,1,2],
          yticklabels=["원본 유지","분리도","교차검증"])
for i,k in enumerate(["raw","corrected","internal_cv"]):
    row = c[c.reference==k].iloc[0]
    col = teal if row.lo>0 else gray
    right.plot([row.lo,row.hi],[i,i],lw=3,color=col,solid_capstyle="round")
    right.scatter(row.pp,i,s=90,color=col,edgecolor="white",zorder=3)
    right.text(-2,i-.25,f"{row.pp:+.2f}   [{row.lo:+.2f}, {row.hi:+.2f}]",
               fontsize=11,color=col,weight="bold")
title(.035,.041,"데이터셋을 같은 비중으로 10,000회 짝지어 재표집했다.  3분할 교차검증과의 차이는 구간에 0을 포함한다.",10,gray,False)
fig.savefig(OUT/"comparison.png",dpi=150)
