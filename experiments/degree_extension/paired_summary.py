"""Recompute paired validation differences directly from saved candidate ranks."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / ".scratch" / "degree_extension"

def score(rank):
    return (rank <= 10) / np.log2(1 + rank)

def load_pair(dataset, seed):
    root = ROOT / dataset / str(seed)
    packs = [np.load(root / m / "dev_ranks.npz") for m in ("baseline", "adaptive")]
    vals = [json.loads((root/m/"metrics.json").read_text()) for m in ("baseline", "adaptive")]
    assert all(np.array_equal(packs[0][k], packs[1][k]) for k in ("user", "item"))
    for z, val in zip(packs, vals):
        assert np.isclose(score(z["rank"]).mean(), val["dev"]["NDCG@10"], atol=1e-10, rtol=0)
        assert np.isclose((z["rank"]<=10).mean(), val["dev"]["HR@10"], atol=1e-10, rtol=0)
    a,b = (z["rank"] for z in packs)
    return packs[0]["user"], score(b)-score(a), (b<=10).astype(float)-(a<=10), vals

def clustered_se(u, diffs):
    _, i = np.unique(u, return_inverse=True)
    scores = np.bincount(i, weights=diffs-diffs.mean())
    g = len(scores)
    return float(np.sqrt(g/(g-1)*np.sum(scores**2))/len(i))

def main():
    stats = {}
    for dataset in ("grocery", "mind"):
        runs={}
        for seed in (2024,2025,2026):
            if all((ROOT/dataset/str(seed)/m/"metrics.json").exists() for m in ("baseline","adaptive")):
                runs[seed] = load_pair(dataset,seed)
        if not runs:
            continue
        rows = []
        for seed, (u,d,h,m) in runs.items():
            rows.append(dict(seed=seed, ndcg_pp=100*d.mean(), hit_pp=100*h.mean(), low_ndcg_pp=100*(m[1]["degree_strata"]["user"]["low"]["NDCG@10"]-m[0]["degree_strata"]["user"]["low"]["NDCG@10"]),
                  low_n=m[0]["degree_strata"]["user"]["low"]["users"],
                  mid_ndcg_pp=100*(m[1]["degree_strata"]["user"]["mid"]["NDCG@10"]-m[0]["degree_strata"]["user"]["mid"]["NDCG@10"]),
                  high_ndcg_pp=100*(m[1]["degree_strata"]["user"]["high"]["NDCG@10"]-m[0]["degree_strata"]["user"]["high"]["NDCG@10"])))
        u=next(iter(runs.values()))[0]
        assert all(np.array_equal(u,r[0]) for r in runs.values())
        d=np.stack([r[1] for r in runs.values()]).mean(axis=0)
        stats[dataset]={"pairs":rows,
           "avg_ndcg_base_pct":100*float(np.mean([r[3][0]["dev"]["NDCG@10"] for r in runs.values()])),
           "avg_ndcg_variant_pct":100*float(np.mean([r[3][1]["dev"]["NDCG@10"] for r in runs.values()])),
           "avg_ndcg_pp":100*float(d.mean()),
           "avg_hr_pp":float(np.mean([r["hit_pp"] for r in rows])),
           "avg_low_ndcg_pp":float(np.mean([r["low_ndcg_pp"] for r in rows])),
           "avg_mid_ndcg_pp":float(np.mean([r["mid_ndcg_pp"] for r in rows])),
           "avg_high_ndcg_pp":float(np.mean([r["high_ndcg_pp"] for r in rows])),
           "ndcg_approx_cluster_se_pp":100*clustered_se(u,d),
           "unique_users":int(len(np.unique(u))),"validation_rows":int(len(u))}
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()


