import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from models.general.MGDCF import MGDCF
from models.general.LightGCN import LightGCNBase
from utils.graph import symmetric_spmm
from utils.sampling import UniformNegativeSampler


class TestMGDCF(unittest.TestCase):
    def setUp(self):
        self.corpus = SimpleNamespace(n_users=3, n_items=3, train_clicked_set={1: {1, 2}, 2: {2}})
        self.options = dict(device=torch.device('cpu'), model_path='', buffer=0, dropout=0,
                            test_all=0, num_neg=2, emb_size=3, n_layers=3, alpha=0.2,
                            beta=0.7, output_l2=0.01, mg_loss='infobpr')

    def create_model(self, **changes):
        return MGDCF(SimpleNamespace(**(self.options | changes)), self.corpus)

    def test_normalization_diffusion_and_gradients(self):
        model = self.create_model()
        adjacency = torch.eye(6)
        for user, item in ((1, 4), (1, 5), (2, 5)):
            adjacency[user, item] = adjacency[item, user] = 1
        inverse = adjacency.sum(dim=1).rsqrt()
        graph = inverse[:, None] * adjacency * inverse[None, :]
        torch.testing.assert_close(model.norm_adj.to_dense(), graph)
        lightgcn = LightGCNBase.build_adjmat(3, 3, self.corpus.train_clicked_set)
        self.assertEqual(lightgcn.nnz, 6)
        self.assertEqual(lightgcn.diagonal().sum(), 0)

        x = model.embedding.weight
        alpha, beta, k = self.options['alpha'], self.options['beta'], self.options['n_layers']
        polynomial = beta ** k * torch.linalg.matrix_power(graph, k)
        for step in range(k):
            polynomial += alpha * beta ** step * torch.linalg.matrix_power(graph, step)
        gamma = beta ** k + alpha * sum(beta ** step for step in range(k))
        actual, expected = model.diffuse(), polynomial @ x / gamma
        torch.testing.assert_close(actual, expected)
        cotangent = torch.arange(x.numel()).reshape_as(x) / 10
        actual_grad = torch.autograd.grad((actual * cotangent).sum(), x)[0]
        torch.testing.assert_close(actual_grad, polynomial.T @ cotangent / gamma)
        torch.testing.assert_close(symmetric_spmm(model.norm_adj, x), graph @ x)

    def test_zero_step_and_output_regularization(self):
        model = self.create_model(n_layers=0)
        torch.testing.assert_close(model.diffuse(), model.embedding.weight)
        batch = {'user_id': torch.tensor([1]), 'item_id': torch.tensor([[2, 1, 2]]), 'batch_size': 1}
        actual = model(batch)
        table = model.embedding.weight.detach()
        expected = (table[[1, 2, 4, 5]] ** 2).sum() / 2
        torch.testing.assert_close(actual['regularization'], expected)
        model.eval()
        torch.testing.assert_close(model.inference(batch)['prediction'], actual['prediction'])
        model.train()
        self.assertIsNone(model._eval_embeddings)

    def test_infobpr_matches_logsumexp_and_binary_bpr(self):
        model = self.create_model(output_l2=0)
        scores = torch.tensor([[1000., 1001., 999.], [-1000., -1001., -999.]], requires_grad=True)
        loss = model.loss({'prediction': scores})
        torch.testing.assert_close(loss, torch.logsumexp(scores - scores[:, :1], dim=1).mean())
        binary = scores[:, :2]
        torch.testing.assert_close(model.loss({'prediction': binary}),
                                   F.softplus(binary[:, 1] - binary[:, 0]).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_blockwise_sampler_rejects_training_positives(self):
        known = {1: {1, 2, 8}, 2: {3, 7, 9}}
        sampler = UniformNegativeSampler(3, 10, known)
        users = [1, 2] * 16500
        negatives = np.empty((len(users), 4), dtype=np.int32)
        np.random.seed(2024)
        sampler.fill(users, negatives)
        self.assertEqual(set(negatives[::2].ravel()), set(range(1, 10)) - known[1])
        self.assertEqual(set(negatives[1::2].ravel()), set(range(1, 10)) - known[2])

    def test_batched_topk_matches_rechorus_collation(self):
        self.corpus.data_df = {'dev': pd.DataFrame({
            'user_id': [1, 2], 'item_id': [1, 2], 'neg_items': [[2, 1], [1, 2]],
        })}
        original = MGDCF.Dataset(self.create_model(), self.corpus, 'dev')
        batched = MGDCF.Dataset(self.create_model(vectorized_sampling=True), self.corpus, 'dev')
        keys = [1, 0, 1]
        expected = original.collate_batch([original[i] for i in keys])
        actual = next(iter(torch.utils.data.DataLoader(
            batched, batch_sampler=[keys], collate_fn=batched.collate_batch,
        )))
        for field in ('user_id', 'item_id'):
            torch.testing.assert_close(actual[field], expected[field])
        self.assertEqual(actual['phase'], expected['phase'])


if __name__ == '__main__':
    unittest.main()
