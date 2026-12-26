"""Run the fixed comparison through ReChorus's command-line entry point."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime

import torch


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    'grocery': ('Grocery_and_Gourmet_Food', 2048, 80),
    'mind': ('MINDTOPK', 32768, 50),
}
MODELS = {
    'BPRMF': {'num_neg': '1', 'l2': '1e-6'},
    'LightGCN': {'num_neg': '1', 'l2': '1e-6', 'n_layers': '4'},
    'MGDCF': {'num_neg': '32', 'l2': '0', 'n_layers': '4',
              'alpha': '0.1', 'beta': '0.9', 'output_l2': '1e-4', 'mg_loss': 'infobpr'},
}


def verified_data(directory):
    manifest_path = ROOT / 'results' / 'data' / f'{directory}.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if directory == 'MINDTOPK' and 'raw_sha256' not in manifest['source']:
        raise ValueError('Prepare the full MIND-Large data before starting formal experiments')
    hashes = {}
    for phase in ('train', 'dev', 'test'):
        with (ROOT / 'data' / directory / f'{phase}.csv').open('rb') as file:
            hashes[phase] = hashlib.file_digest(file, 'sha256').hexdigest()
        if hashes[phase] != manifest[phase]['sha256']:
            raise ValueError(f'{directory}/{phase}.csv differs from its verified manifest')
    return hashes


def project_revision():
    """Identify the actual training source even in an unversioned ZIP."""
    digest = hashlib.sha256()
    for path in [Path(__file__), *sorted((ROOT / 'src').rglob('*.py'))]:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return 'sha256:' + digest.hexdigest()


def run(dataset, model, gpu, hashes, output, mg_loss):
    directory, batch_size, epochs = DATASETS[dataset]
    run_dir = output / dataset / model
    config_path = run_dir / 'config.json'
    final = run_dir / 'metrics.json'
    commit = project_revision()
    if final.exists():
        prior = json.loads(config_path.read_text(encoding='utf-8'))
        if (prior['split_sha256'] != hashes or prior['project_commit'] != commit
                or prior['args']['gpu'] != gpu
                or (model == 'MGDCF' and prior['args']['mg_loss'] != mg_loss)):
            raise ValueError(f'Existing run at {run_dir} has a different configuration. Choose another output directory.')
        print(f'Skipping completed {dataset}/{model} at {run_dir}', flush=True)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / 'train.log').exists():
        previous = run_dir / datetime.now().strftime('interrupted-%Y%m%d-%H%M%S-%f')
        previous.mkdir()
        for filename in ('train.log', 'console.log', 'config.json', 'best.pt'):
            path = run_dir / filename
            if path.exists():
                path.replace(previous / filename)
    options = {
        'model_name': model, 'dataset': directory, 'path': '../data', 'gpu': gpu,
        'random_seed': '2024', 'batch_size': str(batch_size), 'eval_batch_size': '256',
        'emb_size': '64', 'epoch': str(epochs), 'early_stop': '15',
        'optimizer': 'Adam', 'lr': '0.003', 'topk': '5,10', 'metric': 'HR,NDCG',
        'main_metric': 'NDCG@10', 'test_epoch': '-1', 'save_final_results': '0',
        'num_workers': '0', 'buffer': '0', 'test_all': '0',
        'log_file': str(run_dir / 'train.log'), 'metrics_file': str(final),
        'model_path': str(run_dir / 'best.pt'),
        **MODELS[model],
    }
    if model == 'MGDCF':
        options['mg_loss'] = mg_loss
    flags = ['--skip_initial_test', '--no_corpus_cache', '--vectorized_sampling']
    arguments = ['main.py', *flags]
    for key, value in options.items():
        arguments.extend((f'--{key}', value))
    config = {
        'dataset': directory, 'model': model, 'split_sha256': hashes,
        'args': options, 'flags': flags,
        'project_commit': commit,
        'environment': {
            'python': platform.python_version(), 'platform': platform.platform(),
            'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(int(gpu)) if gpu else None,
        },
    }
    config['args'] = {
        key: os.path.relpath(value, ROOT / 'src') if key in ('log_file', 'metrics_file', 'model_path')
        else value for key, value in options.items()
    }
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    print(f'Running {dataset}/{model} → {run_dir}', flush=True)
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
    with (run_dir / 'console.log').open('w', encoding='utf-8') as console:
        subprocess.run([sys.executable, *arguments], cwd=ROOT / 'src', env=env,
                       stdout=console, stderr=subprocess.STDOUT, check=True)
    metrics = json.loads(final.read_text(encoding='utf-8'))
    if gpu and metrics['device'] != 'cuda':
        raise RuntimeError(f'{dataset}/{model} failed to use CUDA')
    print(f'{dataset}/{model} {metrics["test"]}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=tuple(DATASETS) + ('all',), default='all')
    parser.add_argument('--model', choices=tuple(MODELS) + ('all',), default='all')
    parser.add_argument('--gpu', default='0', help='CUDA index, or cpu for explicit CPU runs')
    parser.add_argument('--mg-loss', choices=('infobpr', 'multibpr'), default='infobpr')
    parser.add_argument('--output', type=Path, default=ROOT / '.scratch' / 'reproduction' / 'runs')
    args = parser.parse_args()
    gpu = '' if args.gpu == 'cpu' else args.gpu
    if gpu and (not gpu.isdecimal() or int(gpu) >= torch.cuda.device_count()):
        parser.error('Requested CUDA device is unavailable')
    if args.mg_loss != 'infobpr' and (
        args.model != 'MGDCF' or args.output.resolve() == ROOT / 'results' / 'main'
    ):
        parser.error('Loss ablation requires --model MGDCF and a separate --output directory')
    datasets = DATASETS if args.dataset == 'all' else (args.dataset,)
    models = MODELS if args.model == 'all' else (args.model,)
    for dataset in datasets:
        hashes = verified_data(DATASETS[dataset][0])
        for model in models:
            run(dataset, model, gpu, hashes, args.output.resolve(), args.mg_loss)


if __name__ == '__main__':
    main()
