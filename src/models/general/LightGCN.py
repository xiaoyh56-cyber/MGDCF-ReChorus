# -*- coding: UTF-8 -*-
# @Author  : Chenyang Wang
# @Email   : THUwangcy@gmail.com

import torch
import numpy as np
import torch.nn as nn
import scipy.sparse as sp
from itertools import chain

from models.BaseModel import GeneralModel
from models.BaseImpressionModel import ImpressionModel
from utils.graph import symmetric_spmm

class LightGCNBase(object):
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--n_layers', type=int, default=3,
							help='Number of LightGCN layers.')
		return parser
	
	@staticmethod
	def build_adjmat(user_count, item_count, train_mat, selfloop_flag=False):
		users = np.fromiter(train_mat, dtype=np.int32)
		counts = np.fromiter(map(len, train_mat.values()), dtype=np.int32)
		items = np.fromiter(chain.from_iterable(train_mat.values()), dtype=np.int32, count=int(counts.sum()))
		interactions = sp.csr_matrix((np.ones(len(items), dtype=np.float32), (np.repeat(users, counts), items)),
									 shape=(user_count, item_count))
		adj_mat = sp.bmat([[None, interactions], [interactions.T, None]], format='csr')
		if selfloop_flag:
			adj_mat = adj_mat + sp.eye(adj_mat.shape[0], format='csr')
		degree = np.asarray(adj_mat.sum(axis=1)).ravel()
		scale = np.zeros_like(degree)
		np.power(degree, -0.5, out=scale, where=degree > 0)
		# Multiply endpoint scales together first to keep A_ij and A_ji identical in float32.
		adj_mat.sort_indices()
		row = np.repeat(scale, np.diff(adj_mat.indptr))
		adj_mat.data *= row * scale[adj_mat.indices]
		return adj_mat

	def _base_init(self, args, corpus):
		self.emb_size = args.emb_size
		self.n_layers = args.n_layers
		self.norm_adj = self.build_adjmat(corpus.n_users, corpus.n_items, corpus.train_clicked_set)
		self._base_define_params()
		self.apply(self.init_weights)
	
	def _base_define_params(self):	
		self.encoder = LGCNEncoder(self.user_num, self.item_num, self.emb_size, self.norm_adj, self.n_layers)

	def forward(self, feed_dict):
		self.check_list = []
		user, items = feed_dict['user_id'], feed_dict['item_id']
		u_embed, i_embed = self.encoder(user, items)

		prediction = (u_embed[:, None, :] * i_embed).sum(dim=-1)  # [batch_size, -1]
		u_v = u_embed.repeat(1,items.shape[1]).view(items.shape[0],items.shape[1],-1)
		i_v = i_embed
		return {'prediction': prediction.view(feed_dict['batch_size'], -1), 'u_v': u_v, 'i_v':i_v}

class LightGCN(GeneralModel, LightGCNBase):
	reader = 'BaseReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'n_layers', 'batch_size']

	@staticmethod
	def parse_model_args(parser):
		parser = LightGCNBase.parse_model_args(parser)
		return GeneralModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		GeneralModel.__init__(self, args, corpus)
		self._base_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = LightGCNBase.forward(self, feed_dict)
		return {'prediction': out_dict['prediction']}
	
class LightGCNImpression(ImpressionModel, LightGCNBase):
	reader = 'ImpressionReader'
	runner = 'ImpressionRunner'
	extra_log_args = ['emb_size', 'n_layers', 'batch_size']

	@staticmethod
	def parse_model_args(parser):
		parser = LightGCNBase.parse_model_args(parser)
		return ImpressionModel.parse_model_args(parser)

	def __init__(self, args, corpus):
		ImpressionModel.__init__(self, args, corpus)
		self._base_init(args, corpus)

	def forward(self, feed_dict):
		return LightGCNBase.forward(self, feed_dict)

class LGCNEncoder(nn.Module):
	def __init__(self, user_count, item_count, emb_size, norm_adj, n_layers=3):
		super(LGCNEncoder, self).__init__()
		self.user_count = user_count
		self.item_count = item_count
		self.emb_size = emb_size
		self.layers = [emb_size] * n_layers
		self.norm_adj = norm_adj
		self._eval_embeddings = None

		self.embedding_dict = self._init_model()
		self.register_buffer('sparse_norm_adj',
							 self._convert_sp_mat_to_sp_tensor(self.norm_adj), persistent=False)

	def _init_model(self):
		initializer = nn.init.xavier_uniform_
		embedding_dict = nn.ParameterDict({
			'user_emb': nn.Parameter(initializer(torch.empty(self.user_count, self.emb_size))),
			'item_emb': nn.Parameter(initializer(torch.empty(self.item_count, self.emb_size))),
		})
		return embedding_dict

	@staticmethod
	def _convert_sp_mat_to_sp_tensor(X):
		csr = X.tocsr()
		return torch.sparse_csr_tensor(csr.indptr, csr.indices, csr.data.astype(np.float32), size=csr.shape)

	def train(self, mode=True):
		self._eval_embeddings = None
		return super().train(mode)

	def diffuse(self):
		ego_embeddings = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], 0)
		all_embeddings = [ego_embeddings]

		for k in range(len(self.layers)):
			ego_embeddings = symmetric_spmm(self.sparse_norm_adj, ego_embeddings)
			all_embeddings += [ego_embeddings]

		all_embeddings = torch.stack(all_embeddings, dim=1)
		return torch.mean(all_embeddings, dim=1)

	def forward(self, users, items):
		if self.training or torch.is_grad_enabled():
			all_embeddings = self.diffuse()
		else:
			if self._eval_embeddings is None:
				self._eval_embeddings = self.diffuse()
			all_embeddings = self._eval_embeddings

		user_all_embeddings = all_embeddings[:self.user_count, :]
		item_all_embeddings = all_embeddings[self.user_count:, :]

		user_embeddings = user_all_embeddings[users, :]
		item_embeddings = item_all_embeddings[items, :]

		return user_embeddings, item_embeddings
