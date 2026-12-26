import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.degree_extension.run import AdaptiveMGDCF, MGDCF
from scripts.run_experiments import project_revision


class TestExtension(unittest.TestCase):
    def setUp(self):
        self.corpus = SimpleNamespace(n_users=5, n_items=5,
            train_clicked_set={1: {1}, 2: {1, 2}, 3: {1, 2, 3, 4}, 4: set()})
        self.args = SimpleNamespace(device=torch.device('cpu'), model_path='', buffer=0,
            dropout=0, test_all=0, num_neg=2, emb_size=3, n_layers=4, alpha=.1,
            beta=.9, output_l2=0., mg_loss='infobpr', amplitude=.05)

    def test_user_weights_and_padding(self):
        m = AdaptiveMGDCF(self.args, self.corpus)
        b = m.restart_beta.flatten()
        self.assertTrue(b[1] > b[2] > b[3])
        self.assertAlmostEqual(b[1:4].mean().item(), .9, places=6)
        self.assertTrue(torch.all((b >= .85) & (b <= .95)))
        torch.testing.assert_close(b[[0, 4, 5, 6, 7, 8, 9]], torch.full((7,), .9))

    def test_zero_amplitude_reduces_to_original(self):
        self.args.amplitude = 0.
        base = MGDCF(self.args, self.corpus)
        variant = AdaptiveMGDCF(self.args, self.corpus)
        variant.load_state_dict(base.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in base.parameters()),
                         sum(p.numel() for p in variant.parameters()))
        torch.testing.assert_close(variant.diffuse(), base.diffuse())

    def test_receiver_weight_and_backward(self):
        model = AdaptiveMGDCF(self.args, self.corpus)
        x = model.embedding.weight
        z = x
        b, s = model.restart_beta, model.norm_adj.to_dense()
        for _ in range(4):
            z = torch.diag(b.flatten()) @ s @ z + (1 - b) * x
        actual = model.diffuse()
        torch.testing.assert_close(actual, z)
        torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), x)[0],
                                   torch.autograd.grad(z.square().sum(), x)[0])

    def test_multibpr_averages_pairwise_losses(self):
        self.args.mg_loss = 'multibpr'
        model = MGDCF(self.args, self.corpus)
        s = torch.tensor([[1., 3., 0.], [-1., 1., -5.]])
        expected = -F.logsigmoid(s[:, :1] - s[:, 1:]).mean()
        torch.testing.assert_close(model.loss({'prediction': s}), expected)

    def test_source_identifier_works_in_archive(self):
        self.assertRegex(project_revision(), r'^sha256:[a-f0-9]{64}$')
