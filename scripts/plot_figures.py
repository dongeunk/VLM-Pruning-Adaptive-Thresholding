"""Replot released aggregates or generate the original texture concept diagram."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def conceptual_diagram(output):
    fig, ax = plt.subplots(figsize=(10.4,4.9))
    fig.patch.set_facecolor('#f5f7fb')
    ax.set(xlim=(0,10.4), ylim=(0,4.9))
    ax.axis('off')
    ax.text(.5,4.43,'When pixel variation and feature diversity disagree',color='#172b42',fontsize=17,weight='bold')
    ax.text(.5,4.05,'Illustrative patterns drawn from shapes. Group counts come from the observed main cohort.',color='#43556a',fontsize=9.5)
    panels=[(.5,'High Laplacian / low ERank','18 images in opposing quartiles'),
            (5.42,'Low Laplacian / high ERank','16 images in opposing quartiles')]
    for x,title,label in panels:
        ax.add_patch(patches.FancyBboxPatch((x,1.12),4.47,2.58,boxstyle='round,pad=.07,rounding_size=.16',facecolor='white',edgecolor='#dce4ee'))
        ax.text(x+.19,3.30,title,color='#17334d',fontsize=11.2,weight='bold')
        ax.text(x+.19,1.31,label,color='#324c65',fontsize=9.4)
    for i in range(17):
        color='#274864' if i%2 else '#e4ebf3'
        ax.add_patch(patches.Rectangle((.72+i*.232,1.73),.233,1.35,color=color,lw=0))
    yy,xx=np.mgrid[-1:1:150j,-1:1:240j]
    pattern=np.exp(-((xx+.58)**2+(yy+.05)**2)/.17)*.54
    pattern+=np.exp(-((xx-.25)**2+(yy-.38)**2)/.22)*.48
    pattern+=np.exp(-((xx-.62)**2+(yy+.43)**2)/.13)*.62
    ax.imshow(pattern,extent=(5.65,9.65,1.73,3.08),origin='lower',vmin=0,vmax=1,cmap='GnBu',interpolation='bilinear',aspect='auto',zorder=2)
    ax.text(.52,.65,'Sharp, repeated edges can raise a pixel statistic.',fontsize=9.3,color='#43556a')
    ax.text(5.44,.65,'Soft contrast can coexist with diverse visual features.',fontsize=9.3,color='#43556a')
    fig.savefig(output,dpi=155,bbox_inches='tight',facecolor=fig.get_facecolor())
    plt.close(fig)


def conceptual_diagram_ko(output, font):
    """Regenerate the localized explanatory diagram using a Korean font."""
    fp=FontProperties(fname=str(font))
    fig,ax=plt.subplots(figsize=(10.4,5.1))
    fig.patch.set_facecolor('#f5f7fb')
    ax.set(xlim=(0,10.4),ylim=(0,5.1))
    ax.axis('off')
    ax.text(.5,4.63,'픽셀 변화량과 특징 다양성이 다르게 나타나는 경우',
            fontproperties=fp,fontsize=17,color='#172b42')
    ax.text(.5,4.23,'패턴은 설명용 도식이며, 18장과 16장은 실제 본평가 679장의 순위 비교 결과입니다.',
            fontproperties=fp,fontsize=9.5,color='#43556a')
    panels=[
        (.5,'라플라시안 높음 / 유효 순위 낮음',
         '라플라시안 상위 25% · ERank 하위 25%: 18장'),
        (5.42,'라플라시안 낮음 / 유효 순위 높음',
         '라플라시안 하위 25% · ERank 상위 25%: 16장')]
    for x,title,label in panels:
        ax.add_patch(patches.FancyBboxPatch((x,1.18),4.47,2.68,
            boxstyle='round,pad=.07,rounding_size=.16',
            facecolor='white',edgecolor='#dce4ee'))
        ax.text(x+.19,3.41,title,fontproperties=fp,fontsize=13,color='#17334d')
        ax.text(x+.19,1.40,label,fontproperties=fp,fontsize=10,color='#324c65')
    for i in range(17):
        color='#274864' if i%2 else '#e4ebf3'
        ax.add_patch(patches.Rectangle((.72+i*.232,1.84),.233,1.34,color=color,lw=0))
    yy,xx=np.mgrid[-1:1:150j,-1:1:240j]
    pattern=np.exp(-((xx+.58)**2+(yy+.05)**2)/.17)*.54
    pattern+=np.exp(-((xx-.25)**2+(yy-.38)**2)/.22)*.48
    pattern+=np.exp(-((xx-.62)**2+(yy+.43)**2)/.13)*.62
    ax.imshow(pattern,extent=(5.65,9.65,1.84,3.18),origin='lower',
              vmin=0,vmax=1,cmap='GnBu',interpolation='bilinear',aspect='auto',zorder=2)
    ax.text(.52,.75,'선명한 경계가 반복되면 픽셀 변화량은 높지만\n토큰 특징의 다양성은 낮을 수 있습니다.',
            fontproperties=fp,fontsize=10,color='#43556a',linespacing=1.6,va='top')
    ax.text(5.44,.75,'밝기 변화가 작아도 다양한 시각적 특징이\n포함될 수 있습니다.',
            fontproperties=fp,fontsize=10,color='#43556a',linespacing=1.6,va='top')
    fig.savefig(output,dpi=155,bbox_inches='tight',facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_performance(output):
    data = pd.read_csv(ROOT/'results/main-and-development-performance.csv')
    labels={'ERank-Mean':'ERank-Mean','AttEntropy-Mean':'AttEntropy-Mean',
            'Fixed-1':'Fixed-1','Laplacian-Mean':'Laplacian Default',
            'Laplacian-Tuned-Joint':'Laplacian Tuned'}
    fig,ax=plt.subplots(figsize=(8.5,4.4),layout='constrained')
    colors=['#25628c','#287966','#755995','#b76328','#ae4140']
    for (method,label),color in zip(labels.items(),colors):
        panel=data[(data.cohort=='main')&(data.method==method)].sort_values('k')
        if panel.k.tolist()!=[64,128]:
            raise ValueError(f'Expected one row per budget for {method}')
        ax.plot(panel.k,panel.mean_relative,marker='o',lw=1.7,label=label,color=color)
    ax.set(xlabel='Retained visual tokens',ylabel='Mean performance relative to Full (%)',xticks=[64,128])
    ax.grid(alpha=.23)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,loc='center left',bbox_to_anchor=(1,.5))
    fig.savefig(output,dpi=155,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def plot_backfill(output):
    data = pd.read_csv(ROOT/'results/backfill-summary.csv')
    labels={'ERank-Mean':'ERank-Mean','AttEntropy-Mean':'AttEntropy-Mean',
            'Fixed-1':'Fixed-1','Laplacian-Mean Default':'Laplacian Default',
            'Laplacian-Tuned-Joint':'Laplacian Tuned'}
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),sharey=True,layout='constrained')
    for ax,k in zip(axes,[64,128]):
        cohort=data[(data.cohort=='main')&(data.k==k)]
        panel=cohort.set_index('method').loc[list(labels)]
        if len(panel)!=len(labels) or not np.allclose(panel.mean_greedy+panel.mean_backfill,k):
            raise ValueError(f'Invalid backfill composition for K={k}')
        x=np.arange(len(labels))
        ax.bar(x,panel.mean_greedy,color='#2d5e87',label='Greedy')
        ax.bar(x,panel.mean_backfill,bottom=panel.mean_greedy,color='#b76328',label='Backfill')
        ax.set(title=f'K = {k}',xticks=x,xticklabels=list(labels.values()),ylim=(0,136))
        ax.tick_params(axis='x',labelrotation=28,labelsize=8.5)
        for tick in ax.get_xticklabels():
            tick.set_ha('right')
        ax.grid(axis='y',alpha=.23)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Mean selected tokens per image')
    axes[0].legend(frameon=False,loc='upper left')
    fig.suptitle('Composition of selected tokens | 679 evaluation images',fontsize=13,weight='bold')
    fig.savefig(output,dpi=155,bbox_inches='tight',facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('figure',choices=['performance','backfill','concept','concept-ko'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--font',type=Path,help='Korean-capable font file for concept-ko')
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.figure=='concept-ko':
        if args.font is None or not args.font.is_file():
            p.error('concept-ko requires --font pointing to a Korean-capable font file')
        conceptual_diagram_ko(args.output,args.font)
    else:
        {'performance':plot_performance,'backfill':plot_backfill,'concept':conceptual_diagram}[args.figure](args.output)
