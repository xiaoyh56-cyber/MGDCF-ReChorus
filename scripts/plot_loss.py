"""Draw the Grocery loss comparison from the recorded per-epoch validation scores."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.font_manager import get_font_names

ROOT = Path(__file__).resolve().parents[1]


def plot(folder, destination):
    data = json.loads((folder/'grocery.json').read_text(encoding='utf-8'))
    with (folder/'curves.csv').open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['seed'] == '2024']
    fonts = get_font_names()
    chinese = next((n for n in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if n in fonts), 'DejaVu Sans')
    plt.rcParams.update({'font.family': ['Times New Roman' if 'Times New Roman' in fonts else 'DejaVu Serif', chinese],
                         'font.size': 10.5, 'axes.spines.right':False, 'axes.spines.top':False,
                         'svg.fonttype':'path', 'axes.unicode_minus':False})
    fig, axes = plt.subplots(1, 2, figsize=(7.2,2.6))
    fig.subplots_adjust(left=.102,right=.98, bottom=.21,top=.73,wspace=.36)
    for ax, title, xlim, ylim, ticks, step in zip(axes,
          ['(a)  完整训练过程','(b)  验证得分峰值附近'], [(0,42),(14,32)],
          [(.20,.38),(.358,.370)],[[0,10,20,30,40],[14,18,22,26,30]],[0,1]):
        for name,label,color,style,epoch in [
            ('baseline','InfoBPR','#007F77','-',data['pairs'][0]['baseline']['training']['best_epoch']),
            ('multibpr','MultiBPR','#41689A','--',data['multibpr']['best_epoch'])]:
            series = [r for r in rows if r['method']==name]
            x = [int(r['epoch']) for r in series]
            y = [float(r['dev_NDCG@10']) for r in series]
            ax.plot(x, y, style, lw=1.65, c=color, label=label)
            ax.scatter(epoch, y[epoch-1], s=34, c=color, ec='white', lw=.9, zorder=5)
            if step:
                ax.annotate(str(epoch), (epoch,y[epoch-1]), xytext=(0,6),textcoords='offset points',
                            ha='center',color=color,fontsize=10,weight='bold')
        ax.set(xlim=xlim,ylim=ylim,xticks=ticks,xlabel='训练轮次')
        ax.set_yticks([.36,.363,.366,.369] if step else [.20,.25,.30,.35])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=step))
        ax.set_title(title,fontsize=11,pad=6)
        ax.tick_params(length=3,pad=3,labelsize=10)
        ax.grid(axis='y',alpha=.28,lw=.6)
    axes[0].set_ylabel('验证集 NDCG@10',labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False,
               bbox_to_anchor=(.5,1.04),handlelength=2.6)
    destination.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(destination)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--folder', type=Path, default=ROOT/'results/supplement')
    p.add_argument('--out', type=Path, default=ROOT/'.scratch/loss.svg')
    args = p.parse_args()
    plot(args.folder, args.out)
