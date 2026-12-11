"""Hetero-MGDCF from Hu et al., IEEE TKDE, doi:10.1109/TKDE.2023.3348537."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import GeneralModel
from models.general.LightGCN import LightGCNBase, LGCNEncoder
from utils.graph import symmetric_spmm


class MGDCF(GeneralModel):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'num_neg', 'mg_loss']

    @staticmethod
    def parse_model_args(parser):
        parser = GeneralModel.parse_model_args(parser)
        parser.set_defaults(num_neg=32)
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=4)
        parser.add_argument('--alpha', type=float, default=0.1)
        parser.add_argument('--beta', type=float, default=0.9)
        parser.add_argument('--output_l2', type=float, default=1e-4)
        parser.add_argument('--mg_loss', choices=('infobpr', 'multibpr'), default='infobpr')
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.n_layers = args.n_layers
        self.alpha, self.beta = args.alpha, args.beta
        coefficients = (self.alpha, self.beta, args.output_l2)
        if self.n_layers < 0 or self.num_neg < 1 or any(
            not math.isfinite(value) or value < 0 for value in coefficients
        ):
            raise ValueError('MGDCF requires nonnegative layers and coefficients, and at least one negative')
        self.gamma = self.beta ** self.n_layers + self.alpha * sum(
            self.beta ** step for step in range(self.n_layers)
        )
        if not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError('MGDCF requires a finite, positive gamma')
        self.output_l2 = args.output_l2
        self.mg_loss = args.mg_loss
        self.embedding = nn.Embedding(self.user_num + self.item_num, args.emb_size)
        nn.init.normal_(self.embedding.weight, std=args.emb_size ** -0.5)
        self._eval_embeddings = None

        norm_adj = LightGCNBase.build_adjmat(
            self.user_num, self.item_num, corpus.train_clicked_set, selfloop_flag=True
        )
        graph = LGCNEncoder._convert_sp_mat_to_sp_tensor(norm_adj)
        self.register_buffer('norm_adj', graph, persistent=False)

    def diffuse(self):
        # Equations (2)-(5): restart from layer zero at every step.
        initial = self.embedding.weight
        embedding = initial
        for _ in range(self.n_layers):
            embedding = self.beta * symmetric_spmm(self.norm_adj, embedding) + self.alpha * initial
        return embedding / self.gamma

    def score(self, feed_dict, embedding):
        users = embedding[feed_dict['user_id']]
        items = embedding[self.user_num + feed_dict['item_id']]
        return torch.bmm(items, users.unsqueeze(-1)).squeeze(-1)

    def forward(self, feed_dict):
        embedding = self.diffuse()
        result = {'prediction': self.score(feed_dict, embedding)}
        if self.training and self.output_l2:
            # ID 0 is reserved by ReChorus. Penalize all real output vectors.
            users = embedding[1:self.user_num]
            items = embedding[self.user_num + 1:]
            result['regularization'] = (users.square().sum() + items.square().sum()) / (
                2 * feed_dict['batch_size']
            )
        return result

    def loss(self, out_dict):
        scores = out_dict['prediction']
        if self.mg_loss == 'infobpr':
            # Equation (22): the runner restores the positive candidate to column zero.
            target = scores.new_zeros(scores.shape[0], dtype=torch.long)
            ranking_loss = F.cross_entropy(scores, target)
        else:
            ranking_loss = F.softplus(scores[:, 1:] - scores[:, :1]).mean()
        return ranking_loss + self.output_l2 * out_dict.get('regularization', 0)

    def train(self, mode=True):
        self._eval_embeddings = None
        return super().train(mode)

    @torch.no_grad()
    def inference(self, feed_dict):
        if self._eval_embeddings is None:
            self._eval_embeddings = self.diffuse()
        return {'prediction': self.score(feed_dict, self._eval_embeddings)}
