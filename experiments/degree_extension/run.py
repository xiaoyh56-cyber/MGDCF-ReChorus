"""Paired MGDCF runs. Optionally score the test set after checkpoint selection."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import platform
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from models.general.MGDCF import MGDCF
from utils.graph import symmetric_spmm
from utils import utils

class ValidationReader(BaseReader):
    def _read_data(self):
        import pandas as pd
        self.data_df = {}
        for phase in ('train', 'dev'):
            df = pd.read_csv(ROOT / 'data' / self.dataset / f'{phase}.csv', sep=self.sep)
            self.data_df[phase] = utils.eval_list_columns(df.reset_index(drop=True).sort_values(by=['user_id', 'time']))
        self.data_df['test'] = self.data_df['dev'].iloc[:0]
        self.all_df = pd.concat([self.data_df[p][['user_id','item_id','time']] for p in ('train','dev')])
        self.n_users, self.n_items = [int(self.all_df[c].max())+1 for c in ('user_id','item_id')]
        assert max(map(max, self.data_df['dev']['neg_items'])) < self.n_items

class AdaptiveMGDCF(MGDCF):
    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if not np.isclose(args.alpha+args.beta, 1):
            raise ValueError('Extension requires alpha + beta = 1.')
        deg = np.asarray([len(corpus.train_clicked_set.get(i, ())) for i in range(self.user_num)])
        real = deg[1:] > 0
        a = np.log1p(deg[1:][real])
        g = np.tanh(a-np.median(a))
        g -= g.mean()
        g /= max(1., np.abs(g).max())
        beta = np.full(self.user_num+self.item_num, self.beta)
        beta[1:self.user_num][real] -= args.amplitude*g
        assert np.min(beta)>0 and np.max(beta)<1
        self.register_buffer('restart_beta', torch.tensor(beta, dtype=self.embedding.weight.dtype)[:,None], persistent=False)

    def diffuse(self):
        initial=self.embedding.weight
        z=initial
        for _ in range(self.n_layers):
            z=self.restart_beta*symmetric_spmm(self.norm_adj,z)+(1-self.restart_beta)*initial
        return z

def source_hash():
    files = [Path(__file__), *sorted((ROOT / 'src').rglob('*.py'))]
    checksum = hashlib.sha256()
    for path in files:
        checksum.update(path.relative_to(ROOT).as_posix().encode())
        checksum.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return checksum.hexdigest()


def test_selected(model, corpus, runner, cfg, out, user_deg):
    import pandas as pd
    path = ROOT / 'data' / corpus.dataset / 'test.csv'
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != cfg['split_sha256']['test']:
            raise ValueError('Test candidates differ from the fixed protocol')
    frame = pd.read_csv(path, sep=corpus.sep).sort_values(['user_id','time'])
    corpus.data_df['test'] = utils.eval_list_columns(frame)
    ds = model.Dataset(model, corpus, 'test')
    ds.prepare()
    scores = runner.predict(ds)
    if not np.isfinite(scores).all() or scores.shape != (len(frame), 100):
        raise ValueError('Invalid candidate scores')
    ranks = (scores >= scores[:, :1]).sum(axis=1)
    ids = frame['user_id'].to_numpy()
    cutoff = np.quantile(user_deg[1:], 1 / 3)
    low = user_deg[ids] <= cutoff
    np.savez_compressed(out / 'test_ranks.npz', rank=ranks, low=low, user=ids)
    return {name: runner.evaluate_method(scores[mask], [5, 10], ['HR', 'NDCG'])
            for name, mask in [('all', np.ones_like(low)), ('low', low), ('rest', ~low)]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['grocery','mind'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--amplitude',type=float,choices=[0.,.05],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--evaluate-test', action='store_true', help='Score only the selected checkpoint on test')
    args0=p.parse_args()
    cfg_path=ROOT/'results'/'main'/args0.dataset/'MGDCF'/'config.json'
    cfg=json.loads(cfg_path.read_text())
    args=argparse.Namespace(**cfg['args'])
    # Parse the original options with original defaults and types.
    parser=argparse.ArgumentParser()
    for key,val in {'train':1}.items():
        parser.add_argument('--'+key,type=int,default=val)
    parser=BaseReader.parse_data_args(parser)
    parser=BaseRunner.parse_runner_args(parser)
    parser=MGDCF.parse_model_args(parser)
    words=[w for k,v in cfg['args'].items() for w in ('--'+k,str(v))]
    args,_=parser.parse_known_args(words)
    args.train=1
    args.vectorized_sampling=True
    args.test_epoch=-1
    args.random_seed=args0.seed
    args.amplitude=args0.amplitude
    args.device=torch.device(args0.device)
    torch.set_num_threads(4)
    for phase in ('train','dev'):
        with (ROOT/'data'/args.dataset/(phase+'.csv')).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==cfg['split_sha256'][phase]
    out=ROOT/'.scratch'/('heldout' if args0.evaluate_test else 'degree_extension')/args0.dataset/str(args0.seed)/('adaptive' if args.amplitude else 'baseline')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        raise FileExistsError(out/'metrics.json')
    args.log_file=str(out/'train.log')
    args.model_path=str(out/'best.pt')
    logging.basicConfig(format='%(message)s',level=logging.INFO,handlers=[logging.FileHandler(args.log_file,encoding='utf-8'),logging.StreamHandler()])
    (out/'config.json').write_text(json.dumps({'source_sha256':source_hash(),'base_config':cfg,'runtime':{'torch':torch.__version__,'python':platform.python_version(),'numpy':np.__version__},'extension_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'seed':args.random_seed,'amplitude':args.amplitude,'device':str(args.device),'phases':['train','dev']+(['test'] if args0.evaluate_test else [])},indent=2),encoding='utf-8')
    start=time.perf_counter()
    utils.init_seed(args.random_seed)
    corpus=ValidationReader(args)
    # MIND defined catalog sizes from full protocol; the train/dev files alone must recover them.
    n= {'grocery': (14682,8714),'mind': (267743,8573)}[args0.dataset]
    assert (corpus.n_users, corpus.n_items)==n, (corpus.n_users,corpus.n_items,n)
    model=(AdaptiveMGDCF(args,corpus) if args.amplitude else MGDCF(args,corpus)).to(args.device)
    ds={p:model.Dataset(model,corpus,p) for p in ('train','dev')}
    for d in ds.values():d.prepare()
    runner=BaseRunner(args)
    train=runner.train(ds)
    pred=runner.predict(ds['dev'])
    rank=(pred>=pred[:,:1]).sum(axis=1)
    assert np.isfinite(pred).all()
    u=corpus.data_df['dev']['user_id'].to_numpy()
    item=corpus.data_df['dev']['item_id'].to_numpy()
    user_deg=np.asarray([len(corpus.train_clicked_set.get(i,())) for i in range(corpus.n_users)])
    item_deg=np.bincount([j for v in corpus.train_clicked_set.values() for j in v],minlength=corpus.n_items)
    ndcg=(rank<=10)/np.log2(rank+1)
    def strata(deg):
        # Training catalog tertiles: independent of candidate scores and held-out labels.
        q=np.quantile(deg[1:],[1/3,2/3])
        return q
    detail={}
    for name,deg,ids in [('user',user_deg,u),('item',item_deg,item)]:
        lo,hi=strata(deg); val=deg[ids]
        detail[name]={'train_thresholds':[float(lo),float(hi)]}
        for group,mask in [('low',val<=lo),('mid',(val>lo)&(val<=hi)),('high',val>hi)]:
            detail[name][group]={'rows':int(mask.sum()),'users':len(set(u[mask])),'HR@10':float((rank[mask]<=10).mean()) if mask.any() else None,'NDCG@10':float(ndcg[mask].mean()) if mask.any() else None}
    np.savez_compressed(out/'dev_ranks.npz',rank=rank,user=u,item=item)
    result={'training':train,'dev':runner.evaluate_method(pred,[5,10],['HR','NDCG']),'degree_strata':detail,'seconds':time.perf_counter()-start}
    if args0.evaluate_test:
        result['test'] = test_selected(model, corpus, runner, cfg, out, user_deg)
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    main()



