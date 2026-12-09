from typing import Dict, Tuple
import os
from gpn.utils.config import ModelConfiguration, DataConfiguration
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data
from gpn.nn import uce_loss_soft, entropy_reg, categorical_kl, soft_cross_entropy
from gpn.nn import dirichlet_uncertainty_terms
from gpn.layers import APPNPPropagation, LinearSequentialLayer
from gpn.utils import Prediction, split_hash
from gpn.layers import Density, Evidence
from .model import Model

# what must agree between a student and the teacher cache it is distilled from
_CACHE_DATA_KEYS = (
    'dataset', 'split_no', 'split',
    'train_samples_per_class', 'val_samples_per_class', 'test_samples_per_class',
)


class GPN(Model):
    """Graph Posterior Network distilled from a teacher GNN (Sec. 3.1, 3.2 of the paper)

    Uses the teacher's predictions in place of labels everywhere: the distillation target,
    the class prior in the evidence, and (through ``ce_teacher``) early stopping.
    """

    def __init__(self, params: ModelConfiguration):
        super().__init__(params)

        if self.params.num_layers is None:
            num_layers = 0

        else:
            num_layers = self.params.num_layers

        if num_layers > 2:
            self.input_encoder = LinearSequentialLayer(
                self.params.dim_features,
                [self.params.dim_hidden] * (num_layers - 2),
                self.params.dim_hidden,
                batch_norm=self.params.batch_norm,
                dropout_prob=self.params.dropout_prob,
                activation_in_all_layers=True)
        else:
            self.input_encoder = nn.Sequential(
                nn.Linear(self.params.dim_features, self.params.dim_hidden),
                nn.ReLU(),
                nn.Dropout(p=self.params.dropout_prob))

        self.latent_encoder = nn.Linear(self.params.dim_hidden, self.params.dim_latent)

        use_batched = True if self.params.use_batched_flow else False 
        self.flow = Density(
            dim_latent=self.params.dim_latent,
            num_mixture_elements=self.params.num_classes,
            radial_layers=self.params.radial_layers,
            maf_layers=self.params.maf_layers,
            gaussian_layers=self.params.gaussian_layers,
            use_batched_flow=use_batched)

        self.evidence = Evidence(scale=self.params.alpha_evidence_scale)

        self.propagation = APPNPPropagation(
            K=self.params.K,
            alpha=self.params.alpha_teleport,
            add_self_loops=self.params.add_self_loops,
            cached=False,
            normalization='sym')

        self._teacher_cache_meta = None
        self.register_buffer('teacher_soft', torch.empty(0), persistent=False)
        # stored in checkpoints, so that a loaded model's output doesn't depend on the masks
        self.register_buffer('class_prior', torch.full((self.params.num_classes,), float('nan')))

        if not self.params.distill_teacher_path:
            raise ValueError('GPN requires distill_teacher_path')
        self._load_teacher_cache()

        assert self.params.pre_train_mode in ('encoder', 'flow', None)

    def _load_teacher_cache(self) -> None:
        """Load teacher class probabilities from ``distill_teacher_path`` (not stored in checkpoints)."""
        path = os.path.expanduser(self.params.distill_teacher_path)
        payload = torch.load(path, map_location='cpu', weights_only=True)
        teacher_soft = payload['teacher_soft'].float()
        if teacher_soft.shape[-1] != self.params.num_classes:
            raise ValueError(
                f'teacher_soft has C={teacher_soft.shape[-1]} but model expects '
                f'num_classes={self.params.num_classes}')
        # the student's receptive field must equal the teacher's (Sec. 3.1)
        if self.params.K != payload['num_mp_layers']:
            raise ValueError(
                f'GPN K={self.params.K} must match teacher num_mp_layers={payload["num_mp_layers"]}')
        self._teacher_cache_meta = payload.get('meta') or {}
        self.register_buffer('teacher_soft', teacher_soft, persistent=False)

    def prepare_for_training(self, data: Data) -> None:
        """Set the class prior ``p(c)`` to the teacher's mean prediction on the training nodes."""
        prior = self.teacher_soft[data.train_mask.to(self.teacher_soft.device)].mean(dim=0)
        self.set_class_prior(prior)

    def set_class_prior(self, prior: torch.Tensor) -> None:
        self.class_prior.copy_(prior / prior.sum())

    def validate_data(self, data: Data, data_cfg: DataConfiguration) -> None:
        """Raise if the teacher cache was exported for another dataset, split or graph."""
        if self.teacher_soft.size(0) != data.x.size(0):
            raise ValueError(
                f'teacher_soft has N={self.teacher_soft.size(0)} but the graph has {data.x.size(0)} nodes')

        cached_data = self._teacher_cache_meta.get('data', {})
        mismatches = [
            f'  {key!r}: student={getattr(data_cfg, key)!r} cache={cached_data[key]!r}'
            for key in _CACHE_DATA_KEYS
            if key in cached_data and getattr(data_cfg, key) != cached_data[key]
        ]

        cached_hash = self._teacher_cache_meta.get('split_hash')
        if cached_hash is not None and cached_hash != split_hash(data):
            mismatches.append('  the train/val/test masks differ (check the seed)')

        if mismatches:
            raise ValueError('Teacher cache does not match the student:\n' + '\n'.join(mismatches))

    def load_from_file(self, model_path: str) -> None:
        super().load_from_file(model_path)
        self._load_teacher_cache()

    def forward(self, data: Data) -> Prediction:
        return self.forward_impl(data)

    def feature_path(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stage 1, per node and without the graph: ``(h, z, log q(z, c), beta_ft)``."""
        h = self.input_encoder(x)
        z = self.latent_encoder(h)

        if torch.isnan(self.class_prior).any():
            raise RuntimeError('class prior not set: call prepare_for_training or load a checkpoint')

        # compute feature evidence (with Normalizing Flows)
        # log p(z, c) = log p(z | c) p(c)
        log_q_ft_per_class = self.flow(z) + self.class_prior.view(1, -1).log()

        if '-plus-classes' in self.params.alpha_evidence_scale:
            further_scale = self.params.num_classes
        else:
            further_scale = 1.0

        beta_ft = self.evidence(
            log_q_ft_per_class, dim=self.params.dim_latent,
            further_scale=further_scale).exp()

        return h, z, log_q_ft_per_class, beta_ft

    def feature_alpha(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Feature-level Dirichlet parameters ``alpha_ft = 1 + beta_ft`` and the latent ``z``."""
        _, z, _, beta_ft = self.feature_path(x)
        return 1.0 + beta_ft, z

    def forward_impl(self, data: Data) -> Prediction:
        edge_index = data.edge_index if data.edge_index is not None else data.adj_t
        h, z, log_q_ft_per_class, beta_ft = self.feature_path(data.x)

        alpha_features = 1.0 + beta_ft

        beta = self.propagation(beta_ft, edge_index)
        alpha = 1.0 + beta

        soft = alpha / alpha.sum(-1, keepdim=True)
        logits = None
        log_soft = soft.log()

        max_soft, hard = soft.max(dim=-1)

        feature_tu, feature_au, feature_eu = dirichlet_uncertainty_terms(alpha_features)
        network_tu, network_au, network_eu = dirichlet_uncertainty_terms(alpha)

        # ---------------------------------------------------------------------------------
        pred = Prediction(
            # predictions and intermediary scores
            teacher_soft=self.teacher_soft,
            alpha=alpha,
            soft=soft,
            log_soft=log_soft,
            hard=hard,

            logits=logits,
            latent=z,
            latent_features=z,

            hidden=h,
            hidden_features=h,

            evidence=beta.sum(-1),
            evidence_ft=beta_ft.sum(-1),
            log_ft_per_class=log_q_ft_per_class,

            # prediction confidence scores
            prediction_confidence_aleatoric=max_soft,
            prediction_confidence_epistemic=alpha[torch.arange(hard.size(0)), hard],
            prediction_confidence_structure=None,

            # sample confidence scores
            sample_confidence_aleatoric=max_soft,
            sample_confidence_epistemic=alpha.sum(-1),
            sample_confidence_features=alpha_features.sum(-1),
            sample_confidence_structure=None,

            # custom uncertainty scores (full-node, all classes)
            feature_total_uncertainty=feature_tu,
            feature_aleatoric_uncertainty=feature_au,
            feature_epistemic_uncertainty=feature_eu,
            network_total_uncertainty=network_tu,
            network_aleatoric_uncertainty=network_au,
            network_epistemic_uncertainty=network_eu,
        )
        # ---------------------------------------------------------------------------------

        return pred

    def get_optimizer(self, lr: float, weight_decay: float) -> Tuple[optim.Adam, optim.Adam]:
        flow_lr = lr if self.params.factor_flow_lr is None else self.params.factor_flow_lr * lr
        flow_weight_decay = weight_decay if self.params.flow_weight_decay is None else self.params.flow_weight_decay

        flow_params = list(self.flow.named_parameters())
        flow_param_names = [f'flow.{p[0]}' for p in flow_params]
        flow_param_weights = [p[1] for p in flow_params]

        all_params = list(self.named_parameters())
        params = [p[1] for p in all_params if p[0] not in flow_param_names]

        # all params except for flow
        flow_optimizer = optim.Adam(flow_param_weights, lr=flow_lr, weight_decay=flow_weight_decay)
        model_optimizer = optim.Adam(
            [{'params': flow_param_weights, 'lr': flow_lr, 'weight_decay': flow_weight_decay},
             {'params': params}],
            lr=lr, weight_decay=weight_decay)

        return model_optimizer, flow_optimizer

    def get_warmup_optimizer(self, lr: float, weight_decay: float) -> optim.Adam:
        model_optimizer, flow_optimizer = self.get_optimizer(lr, weight_decay)

        if self.params.pre_train_mode == 'encoder':
            warmup_optimizer = model_optimizer
        else:
            warmup_optimizer = flow_optimizer

        return warmup_optimizer

    def loss(self, prediction: Prediction, data: Data) -> Dict[str, torch.Tensor]:
        """Distillation objective (Sec. 3.2), summed or averaged over the training nodes."""
        mask = data.train_mask
        alpha, teacher = prediction.alpha[mask], self.teacher_soft[mask]
        n_train = mask.sum() if self.params.loss_reduction == 'mean' else 1
        omega = self.params.omega

        # prediction matching: E_{p ~ Dir(alpha)}[-log Pr(teacher | p)]
        matching = uce_loss_soft(alpha, teacher, reduction='sum')
        # posterior regularization: -lambda H[Dir(alpha)]
        regularization = entropy_reg(alpha, self.params.lambda_reg, approximate=True, reduction='sum')
        # uncertainty alignment: KL(student mean || teacher)
        alignment = categorical_kl(prediction.soft[mask], teacher, reduction='sum')

        return {
            'UCE': (1.0 - omega) * matching / n_train,
            'REG': regularization / n_train,
            'KL': omega * alignment / n_train,
        }

    def warmup_loss(self, prediction: Prediction, data: Data) -> Dict[str, torch.Tensor]:
        if self.params.pre_train_mode == 'encoder':
            mask = data.train_mask
            return {'CE': soft_cross_entropy(prediction.log_soft[mask], self.teacher_soft[mask])}

        return self.loss(prediction, data)

    def likelihood(self, prediction: Prediction, data: Data) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class FeatureUncertainty(nn.Module):
    """The student's feature-level AU or EU as a function of node features, for DeepSHAP (Sec. 3.3).

    ``forward(x) -> [N, 1]``, the same values as ``Prediction.feature_{aleatoric,epistemic}_uncertainty``.
    The class prior is the student's own buffer, derived from the teacher, never from labels.
    """

    def __init__(self, gpn: GPN, utype: str):
        super().__init__()
        if utype not in ('au', 'eu'):
            raise ValueError(f"utype must be 'au' or 'eu', got {utype!r}")
        self.gpn = gpn
        self.utype = utype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha_features, _ = self.gpn.feature_alpha(x)
        _, aleatoric, epistemic = dirichlet_uncertainty_terms(alpha_features)
        return (aleatoric if self.utype == 'au' else epistemic).unsqueeze(-1)
