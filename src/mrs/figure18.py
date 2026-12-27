"""Draw the two primary paired contrasts directly from the checked result tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib import ticker as tick
from matplotlib.transforms import blended_transform_factory

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'results'/'12-18'/'18'
OUT=ROOT/'research'/'12-18'/'comparison18.png'
METHODS=[('direct','축소 실험 1위'),('wide','네 경로 고정식'),
         ('wide_radial_C','다섯 경로 + 거리'),('mrh','MR-Hydra')]
INK='#182f46'
GRAY='#455e74'
LINE='#d8e2eb'
COOL='#28598b'
FAST='#077564'
LOSS='#b04338'


def rows(file):
    with (DATA/(file+'.csv')).open(encoding='utf-8-sig') as f:
        return {r['other']:r for r in csv.DictReader(f)
                if r['scope']=='sealed' and r.get('metric','accuracy')=='accuracy'}


def draw():
    names={f.name for f in fm.fontManager.ttflist}
    family=next((n for n in ['Malgun Gothic','Noto Sans CJK KR','NanumGothic','AppleGothic']
                 if n in names),None)
    if family is None:
        raise RuntimeError('Install a Korean font such as Noto Sans CJK KR to draw this figure.')
    plt.rcParams.update({'font.family':[family,'DejaVu Sans'],'font.size':11,'text.color':INK,'axes.unicode_minus':False})
    fig=plt.figure(figsize=(11,4.32),facecolor='white')
    fig.text(.027,.92,'MRS의 정확도 차이와 실행 속도',fontsize=18,weight='bold',va='center')
    fig.text(.973,.92,'시계열 분류  |  기본 분할',ha='right',va='center',color=GRAY,fontsize=11)
    fig.text(.027,.79,'비교 대상',color=GRAY,weight='bold')
    fig.text(.205,.79,'자료 수',color=GRAY,weight='bold',ha='right')
    a=rows('contrasts')
    t=rows('cost')
    for ix,(ls,title,xlim,ref,ticks,label) in enumerate([
            (.245,'평균 정확도 차이  (%p)',(-3.22,2.26),0,[-3,-2,-1,0,1,2],'MRS − 비교 대상'),
            (.657,'총시간 비율의 중앙값  (배)',(0,5.85),1,[0,1,2,3,4,5],'비교 대상 ÷ MRS')]):
        width=.272 if ix==0 else .222
        ax=fig.add_axes([ls,.245,width,.505],facecolor='none')
        ax.set(xlim=xlim,ylim=(-.45,3.55),xticks=ticks,yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='x',length=0,pad=5,labelsize=10,colors=GRAY)
        ax.xaxis.set_major_formatter(tick.FuncFormatter(
            lambda v,pos: (f'{v:+.0f}' if not ix and v else f'{v:.0f}').replace('-','−')))
        fig.text(ls,.79,title,weight='bold',fontsize=12)
        fig.text(ls+width+.082,.79,label,ha='right',color=GRAY,fontsize=9)
        trans=blended_transform_factory(fig.transFigure,ax.transData)
        for x in ticks:
            ax.axvline(x,color=GRAY if x==ref else LINE,lw=1.35 if x==ref else .65,
                       ls=(0,(3,3)) if x==ref else '-',zorder=0)
        for i,(method,name) in enumerate(METHODS):
            y=3-i
            entry=(t if ix else a)[method]
            assert a[method]['groups']==t[method]['paired']
            point=float(entry['median' if ix else 'group_mean'])
            low,high=float(entry['low']),float(entry['high'])
            assert xlim[0]<low<=point<=high<xlim[1]
            color=FAST if low>ref else LOSS if high<ref else COOL
            ax.plot([low,high],[y,y],color=color,lw=2.1,solid_capstyle='round',zorder=2)
            ax.plot([point],[y],marker='o' if ix==0 else 'D',color=color,markersize=7,zorder=3)
            if ix==0:
                fig.text(.027,y,name,va='center',transform=trans,fontsize=11)
                fig.text(.205,y,entry['groups'],ha='right',va='center',color=GRAY,transform=trans)
            val=(f'{point:.2f}' if ix else f'{point:+.2f}').replace('-','−')
            fig.text(ls+width+.078,y,val,transform=trans,ha='right',va='center',
                     color=color,fontsize=12,weight='bold')
    fig.text(.027,.073,'가로선은 데이터 출처를 10,000번 재추출한 95% 구간이다.  정확도 차이가 0보다 크면 더 정확하고, 시간 비율이 1보다 크면 더 빠르다.',
             color=GRAY,fontsize=10.4)
    fig.savefig(OUT,dpi=165,metadata={'Software':'MRS'})
    plt.close(fig)


if __name__=='__main__':
    draw()
