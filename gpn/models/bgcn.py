from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data
from gpn.layers import BayesianGCNConv
from gpn.layers.bayesian import get_sigma
from gpn.nn import depeweg_uncertainty_terms
from gpn.utils import Prediction, apply_mask, ModelConfiguration
from .model import Model

# fixed weight samples propagated together; bounds the [edges, samples * hidden] message tensor
SAMPLE_CHUNK = 20


class BayesianGCN(Model):
    """Bayesian GCN teacher (§4.4): a 2-layer GCN whose weights are learnt with Bayes-by-Backprop.

    Training draws fresh weights in every forward. After ``fix_samples``, an eval-mode forward uses one fixed,
    seeded set of weight draws instead, so that every measurement of the teacher sees the same model.
    """

    def __init__(self, params: ModelConfiguration):
        super().__init__(params)
        if params.num_layers not in (None, 2):
            raise ValueError(f'BayesianGCN has 2 layers, got num_layers={params.num_layers}')
        self.num_mp_layers = 2
        self.samples = params.bayesian_samples
        self.var_eps = 1.0e-8

        self.conv_1 = BayesianGCNConv(
            params.dim_features, params.dim_hidden,
            pi=params.pi, sigma_1=params.sigma_1,
            sigma_2=params.sigma_2)

        self.conv_2 = BayesianGCNConv(
            params.dim_hidden, params.num_classes,
            pi=params.pi, sigma_1=params.sigma_1,
            sigma_2=params.sigma_2)

        activation = []
        activation.append(nn.ReLU())
        self.activation = nn.Sequential(*activation)

        # standard-normal draws behind the fixed weight samples; not part of the checkpoint
        for name in self._EPS:
            self.register_buffer(name, torch.empty(0), persistent=False)

    _EPS = ('eps_w1', 'eps_b1', 'eps_w2', 'eps_b2')

    @property
    def num_fixed_samples(self) -> int:
        return self.eps_w1.size(0) if self.eps_w1.numel() else 0

    def fix_samples(self, num: int, seed: int) -> None:
        """Draw ``num`` weight samples once, from a generator seeded with ``seed``, for every later eval forward."""
        generator = torch.Generator().manual_seed(seed)
        device = self.conv_1.w_mu.device
        for (w, b), conv in (((self._EPS[0], self._EPS[1]), self.conv_1), ((self._EPS[2], self._EPS[3]), self.conv_2)):
            self.register_buffer(w, torch.randn((num, *conv.w_mu.shape), generator=generator).to(device),
                                 persistent=False)
            self.register_buffer(b, torch.randn((num, *conv.b_mu.shape), generator=generator).to(device),
                                 persistent=False)

    def forward_impl(self, data: Data, sample: bool = False, calculate_log_probs: bool = False) -> torch.Tensor:
        edge_index = data.edge_index if data.edge_index is not None else data.adj_t
        x = self.conv_1(
            data.x, edge_index,
            sample=sample, calculate_log_probs=calculate_log_probs)

        x = self.activation(x)

        x = self.conv_2(
            x, edge_index,
            sample=sample, calculate_log_probs=calculate_log_probs)

        return torch.softmax(x, dim=-1)

    def _fixed_softs(self, data: Data) -> Tensor:
        """Class probabilities under each fixed weight sample ``[N, S, C]``, a few samples per propagation."""
        edge_index = data.edge_index if data.edge_index is not None else data.adj_t
        chunks = []
        for start in range(0, self.num_fixed_samples, SAMPLE_CHUNK):
            window = slice(start, start + SAMPLE_CHUNK)
            chunks.append(self._softs_given(data.x, edge_index, *(getattr(self, n)[window] for n in self._EPS)))
        return torch.cat(chunks, dim=1)

    def _softs_given(self, x: Tensor, edge_index, eps_w1: Tensor, eps_b1: Tensor,
                     eps_w2: Tensor, eps_b2: Tensor) -> Tensor:
        """``forward_impl`` for s weight samples at once. Propagation is linear in the features, so the samples
        share one propagation of their concatenated columns."""
        c1, c2 = self.conv_1, self.conv_2
        w1 = c1.w_mu + eps_w1 * get_sigma(c1.w_rho)  # [s, d, h]
        b1 = c1.b_mu + eps_b1 * get_sigma(c1.b_rho)  # [s, h]
        s, d, h = w1.shape
        hidden = x @ w1.permute(1, 0, 2).reshape(d, s * h)
        hidden = c1.propagation(hidden, edge_index).view(-1, s, h) + b1
        hidden = self.activation(hidden)

        w2 = c2.w_mu + eps_w2 * get_sigma(c2.w_rho)  # [s, h, C]
        b2 = c2.b_mu + eps_b2 * get_sigma(c2.b_rho)  # [s, C]
        logits = torch.einsum('nsh,shc->nsc', hidden, w2)
        n, _, c = logits.shape
        logits = c2.propagation(logits.reshape(n, s * c), edge_index).view(n, s, c) + b2
        return torch.softmax(logits, dim=-1)

    def forward(self, data: Data, sample: bool = True, calculate_log_probs: bool = False) -> Prediction:
        if not self.training and self.num_fixed_samples and sample:
            return self._prediction(self._fixed_softs(data))

        samples = self.samples if sample else 1
        num_nodes = data.x.size(0)

        softs = torch.zeros(num_nodes, samples, self.params.num_classes).to(data.x.device)
        log_priors = torch.zeros(samples).to(data.x.device)
        log_qs = torch.zeros(samples).to(data.x.device)

        for i in range(samples):
            softs[:, i, :] = self.forward_impl(
                data, sample=sample, calculate_log_probs=calculate_log_probs)

            if self.training or calculate_log_probs:
                log_priors[i] = self.log_prior()
                log_qs[i] = self.log_q()

        return self._prediction(softs, log_priors.mean(), log_qs.mean())

    def _prediction(self, softs: Tensor, log_prior: Optional[Tensor] = None,
                    log_q: Optional[Tensor] = None) -> Prediction:
        soft = softs.mean(1)

        log_soft = torch.log(soft + 1.0e-10)
        max_soft, hard = soft.max(-1)

        # empirical variance p_c^{(i)} of predicted class (zero with a single sample)
        var = torch.var(softs, dim=-2) if softs.size(1) > 1 else torch.zeros_like(soft)
        var_predicted = var[torch.arange(hard.size(0)), hard]

        # empirical variance of p^{(i)}, i.e. overall variance
        # var is tr of var_c
        var = var.sum(-1)

        total, aleatoric, epistemic = depeweg_uncertainty_terms(softs)
        # ---------------------------------------------------------------------------------
        pred = Prediction(
            # prediction and intermediary scores
            soft=soft,
            log_soft=log_soft,
            hard=hard,
            var=var,
            var_predicted=var_predicted,
            softs=softs,

            log_prior=None if log_prior is None else log_prior.view(1),
            log_q=None if log_q is None else log_q.view(1),

            # prediction confidence
            prediction_confidence_aleatoric=max_soft,
            prediction_confidence_epistemic=1.0 / (var_predicted + self.var_eps),
            prediction_confidence_structure=None,

            # sample confidence
            sample_confidence_aleatoric=max_soft,
            sample_confidence_epistemic=1.0 / (var + self.var_eps),
            sample_confidence_features=None,
            sample_confidence_structure=None,

            # Depeweg decomposition (§4.4), the teacher's AU and EU
            network_total_uncertainty=total,
            network_aleatoric_uncertainty=aleatoric,
            network_epistemic_uncertainty=epistemic,
        )
        # ---------------------------------------------------------------------------------

        return pred

    def log_prior(self) -> torch.Tensor:
        return self.conv_1.log_prior + self.conv_2.log_prior

    def log_q(self) -> torch.Tensor:
        return self.conv_1.log_q + self.conv_2.log_q

    def loss(self, prediction: Prediction, data: Data) -> Dict[str, torch.Tensor]:
        return {**self.ELBO_loss(prediction, data)}

    def ELBO_loss(self, prediction: Prediction, data: Data) -> Dict[str, torch.Tensor]:
        """The ELBO: ``log q - log p``, each averaged over the weights, plus the mean NLL, both
        averaged over the samples. Standard Bayes-by-Backprop sums over the weights and divides by the number of
        training nodes; that KL is far stronger and made the CoraML teacher underfit."""
        log_softs = torch.log(1.0e-10 + prediction.softs)
        nll = 0
        for s in range(log_softs.size(1)):
            y_hat = log_softs[:, s, :]
            y_hat, y = apply_mask(data, y_hat, split='train')
            nll += F.nll_loss(y_hat, y)
        nll = nll / log_softs.size(1)
        kl = (prediction.log_q - prediction.log_prior).sum()
        return {'KL': kl, 'NLL': nll}
