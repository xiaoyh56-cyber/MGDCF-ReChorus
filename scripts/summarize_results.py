"""Produce the main results table and Chinese figures from completed runs."""

import argparse
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from run_experiments import DATASETS, MODELS, ROOT


DISPLAY = {'grocery': 'Grocery 电商', 'mind': 'MIND 新闻'}
METRICS = ('HR@5', 'HR@10', 'NDCG@5', 'NDCG@10')
COLORS = dict(zip(MODELS, ('#8496a9', '#42699a', '#008177')))
EPOCH = re.compile(r'Epoch\s+(\d+)\s+loss=.*?dev=\(.*?NDCG@10:([.\d]+)')


def load_results(runs):
    results = []
    for dataset in DATASETS:
        run_parent = runs / dataset
        for model in MODELS:
            directory = run_parent / model
            metrics = json.loads((directory / 'metrics.json').read_text(encoding='utf-8'))
            config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
            logfile = directory / 'train.log'
            log = logfile.read_text(encoding='utf-8') if logfile.exists() else ''
            curve = [(int(epoch), float(value)) for epoch, value in EPOCH.findall(log)]
            if (logfile.exists() and len(curve) != metrics['epochs']) or any(
                not 0 <= metrics[split][key] <= 1 for split in ('dev', 'test') for key in METRICS
            ):
                raise ValueError(f'Unexpected log or metrics at {directory}')
            results.append((dataset, model, config, metrics, curve))
    for dataset in DATASETS:
        subset = [entry for entry in results if entry[0] == dataset]
        fingerprints = [entry[2]['split_sha256'] for entry in subset]
        if any(item != fingerprints[0] for item in fingerprints):
            raise ValueError(f'Split fingerprints differ across models in {dataset}')
    return results


def plot_metric(results, metric, destination):
    fig, ax = plt.subplots(figsize=(7.1, 3.6), layout='constrained')
    values = {(dataset, model): record['test'][metric] for dataset, model, _, record, _ in results}
    x = np.arange(len(DATASETS))
    width = 0.24
    for index, model in enumerate(MODELS):
        bars = ax.bar(x + (index - 1) * width, [values[dataset, model] for dataset in DATASETS],
                      width, color=COLORS[model], label=model)
        ax.bar_label(bars, labels=[f'{bar.get_height():.2%}' for bar in bars], padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=list(DISPLAY.values()), xlabel='数据集',
           ylabel=f'测试集 {metric}', title=f'三种模型的 {metric} 对比',
           ylim=(0, max(values.values()) * 1.22))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.legend(title='推荐模型', frameon=False, ncols=3, loc='upper right')
    fig.savefig(destination / f'{metric.replace("@", "")}.png', dpi=240)
    plt.close(fig)


def plot_convergence(results, destination):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(8.2, 3.6), layout='constrained')
    for dataset, ax in zip(DATASETS, axes):
        for key, model, _, record, curve in results:
            if key != dataset:
                continue
            epochs, values = zip(*curve)
            ax.plot(epochs, values, color=COLORS[model], label=model, linewidth=1.65)
            ax.scatter(record['best_epoch'], record['dev']['NDCG@10'], color=COLORS[model], s=20, zorder=3)
        ax.set(title=DISPLAY[dataset], xlabel='训练轮数', ylabel='验证集 NDCG@10')
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    axes[0].legend(title='推荐模型', frameon=False, loc='lower right')
    fig.suptitle('验证集收敛曲线与选中轮次', fontsize=12)
    fig.savefig(destination / 'convergence.png', dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, default=ROOT / 'results' / 'main')
    parser.add_argument('--output', type=Path, default=ROOT / '.scratch' / 'summary')
    args = parser.parse_args()
    results = load_results(args.runs)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'main_results.csv').open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(('数据集', '模型', '最优轮次', '训练轮数', '验证 NDCG@10',
                         *METRICS, '耗时（秒）', 'PyTorch 峰值显存（MiB）'))
        for dataset, model, _, record, _ in results:
            writer.writerow((DISPLAY[dataset], model, record['best_epoch'], record['epochs'],
                             record['dev']['NDCG@10'], *(record['test'][metric] for metric in METRICS),
                             record['seconds'], record.get('peak_cuda_mib', '')))

    chinese_fonts = ('Microsoft YaHei', 'Noto Sans CJK SC', 'Noto Sans SC', 'PingFang SC',
                     'SimHei', 'WenQuanYi Zen Hei')
    installed = set(font_manager.get_font_names())
    font = next((name for name in chinese_fonts if name in installed), None)
    if font is None:
        raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC before generating figures')
    plt.rcParams.update({'font.family': font, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.axisbelow': True, 'axes.grid': True, 'axes.grid.axis': 'y',
                         'grid.alpha': 0.22})
    destination = output / 'figures'
    destination.mkdir(exist_ok=True)
    for metric in ('HR@10', 'NDCG@10'):
        plot_metric(results, metric, destination)
    if all(curve for _, _, _, _, curve in results):
        plot_convergence(results, destination)
    else:
        print('Summary and bars ready. For convergence curves, use --runs with six fresh train.log files.')


if __name__ == '__main__':
    main()
