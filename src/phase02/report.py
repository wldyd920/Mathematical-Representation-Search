"""Verify frozen result tables and draw reproducible evidence panels."""
from common import OUT, np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter


def load(key):
    return pd.read_csv(OUT/(key+".csv"))


def check():
    counts = dict(alignment=48,behavior=24,dag=6,deferred=96,geometry=270,hybrid=1260,
                  identification=120,interaction=216,interaction_tasks=12,invariance=18,
                  inverse_audit=12,laws=180,learning=9,memory=12,neural=288,nguyen=48,
                  operator_transfer=80,paired=6912,reconstruction=32,replication=54,
                  resolution=64,rollout=72,routing=756,search=12,selection=216,
                  spectral=160,structure=6,timing=36,unseen_operators=1440)
    for key,n in counts.items():
        t = load(key)
        assert len(t)==n, key
        if key!='invariance':
            assert not t.isna().any().any(),key
        for col in ("median","p95","within1","within5","top1"):
            if col in t:
                assert np.isfinite(t[col]).all() and t[col].min()>=0
        if "within1" in t:
            assert (t.within1<=t.within5).all() and (t.within5<=1).all()
    for key,cols in [("interaction",["seed","task","group","noise"]),
                     ("routing",["dim","seed","noise","suite","op"]),
                     ("hybrid",["dim","seed","noise","suite","op"]),
                     ("selection",["seed","noise","suite","op"])]:
        d = load(key)
        col = "chosen" if key=="interaction" else "selected"
        assert (d.groupby(cols)[col].sum()==1).all()
    assert load("structure").bit_mismatches.sum()==0
    p = load("paired")
    assert (p.query("method=='source'").nrmse==0).all()
    print("checked",len(counts),"tables,",sum(counts.values()),"rows")
    print(load("interaction").query("chosen==1").groupby(["noise","group"]).agg(
        median_task_error=("median","median"),within1=("within1","mean")))
    print(p.query("mode=='growth' and m==8").groupby("method").agg(
        median=("nrmse","median"),within5=("nrmse",lambda a:(a<=.05).sum())))


def figure():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic","Noto Sans CJK KR","AppleGothic","NanumGothic"):
        if name in fonts:
            plt.rcParams["font.family"] = name
            break
    else:
        print("Install a Korean font to regenerate the optional chart.")
        return
    plt.rcParams.update({"axes.unicode_minus":False,"text.color":"#142C42",
                         "axes.labelcolor":"#142C42","xtick.color":"#38556a","ytick.color":"#38556a"})
    fig,axes = plt.subplots(1,2,figsize=(12.8,5.25))
    fig.subplots_adjust(left=.075,right=.985,top=.73,bottom=.24,wspace=.255)
    fig.text(.045,.905,"MRS  /  02.6     연산 구조와 표현 방식에 따라 달라지는 복원 성공률",fontsize=17,weight="bold")
    fig.text(.046,.835,"서로 다른 기준으로 평가한 두 실험이다. 막대는 해당 오차 이하로 함숫값을 복원한 비율이다.",fontsize=11)
    d = load("interaction").query("noise==0.001")
    table = d.groupby(["group","model"]).within1.mean().unstack()
    r = load("paired").query("m==8")
    rollout = (r.nrmse<=.05).groupby([r["mode"],r.method]).mean().unstack()
    for ax,t,labels,models,title,ticks in [
            (axes[0],table,["additive","local_cross","remote_cross"],
             [("additive","더하기만"),("interaction","현재 위치와의 곱 추가")],
             "① 새로운 연산 학습  ·  오차 1% 이하",["덧셈형","현재 × 다른 위치","다른 두 위치"]),
            (axes[1],rollout,["contraction","growth","stronger"],
             [("flat","단일 벡터"),("deferred","연산 순서 보존")],
             "② 함수 10회 합성  ·  오차 5% 이하",["수축","진동 증가","강한 진동"])]:
        ax.set_title(title,fontsize=12,loc="left",weight="bold",pad=12)
        for i,(key,legend) in enumerate(models):
            vals = t.loc[labels,key].values
            bars = ax.bar(np.arange(3)+.19*(2*i-1),vals,width=.36,
                          color=("#839DB4","#007E75")[i],label=legend)
            ax.bar_label(bars,[f"{x:.0%}" if x in (0,1) else f"{x:.1%}" for x in vals],
                         padding=3,fontsize=10)
        ax.set_ylim(0,1.17)
        ax.set_xticks(range(3),ticks)
        ax.set_yticks([0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y",color="#DAE3EA")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.legend(loc="lower center",bbox_to_anchor=(.5,-.34),frameon=False,ncol=2,fontsize=10)
    fig.text(.05,.035,"① 유형당 12개 연산 × 256개 시험 함수, 시연 잡음 0.1%     ② 유형당 384개 함수, 저장값 112개, 임의 위상",fontsize=10)
    fig.savefig(OUT/"summary.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    check()
    figure()
