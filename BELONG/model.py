"""Core BELONG neural architecture and multi-relation learning objectives."""

from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import Config


class DualHeadCellEncoder(nn.Module):
    """Expression encoder with separate classification and contrastive projection heads.

    Maps single-cell expression profiles x_i -> h_i ->
      - classification projection z_i = [z_i^struct; z_i^sem] in R^1024
      - contrastive projection q_i in R^{d_c}
    """

    def __init__(self, in_features: int, n_seen: int, config: Config) -> None:
        super().__init__()
        self.struct_dim = config.struct_dim
        self.proto_dim = config.proto_dim

        # Shared cellular expression encoder
        enc_layers = [nn.Dropout(p=config.dropout)]
        prev = in_features
        for i, hdim in enumerate(config.encoder_dims):
            enc_layers.append(nn.Linear(prev, hdim))
            if i < len(config.encoder_dims) - 1:
                enc_layers.append(nn.ReLU())
            prev = hdim
        self.encoder = nn.Sequential(*enc_layers)

        # Contrastive projection head (linear base; upgraded to 2-layer MLP in BELONGNet)
        self.contrastive_head: nn.Module = nn.Linear(prev, n_seen)

        # Classification projection head (initialized at struct_dim; widened to proto_dim in BELONGNet)
        cls_layers = [nn.Dropout(p=config.dropout)]
        c_prev = prev
        for hdim in config.classifier_dims:
            cls_layers.append(nn.Linear(c_prev, hdim))
            cls_layers.append(nn.ReLU())
            cls_layers.append(nn.Dropout(p=config.dropout))
            c_prev = hdim
        cls_layers.append(nn.Linear(c_prev, config.struct_dim))
        self.classifier = nn.Sequential(*cls_layers)

    def encode_contrastive(self, x: torch.Tensor) -> torch.Tensor:
        return self.contrastive_head(self.encoder(x))

    def encode_classification(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.contrastive_head(h), self.classifier(h)


class BELONGNet(nn.Module):
    """BELONG network combining fixed dual-block prototypes with 3-relation learning.

    Three coordinated objectives:
      1. L_CE  (Cell-Type):  Seen-class cosine cross-entropy against fixed dual-block prototypes.
      2. L_con (Cell-Cell):  Neighbour-guided momentum contrast with FIFO negative key queue.
      3. L_hie (Type-Type):  Full-ontology signed hierarchy constraint on the 256-D structural block
                             across all 2,209 fixed structural prototypes.
    """

    def __init__(
        self,
        in_features: int,
        prototypes: np.ndarray,
        struct_prototypes: np.ndarray,
        seen_indices: np.ndarray,
        config: Config,
    ) -> None:
        super().__init__()
        self.config = config
        self.rep_dim = config.encoder_dims[-1]

        n_seen = int(len(seen_indices))
        self.encoder_q = DualHeadCellEncoder(in_features, n_seen, config)
        self.encoder_k = DualHeadCellEncoder(in_features, n_seen, config)

        if config.use_contrastive_mlp:
            dim_mlp = self.rep_dim
            self.encoder_q.contrastive_head = nn.Sequential(
                nn.Linear(dim_mlp, dim_mlp),
                nn.BatchNorm1d(dim_mlp),
                nn.ReLU(),
                nn.Linear(dim_mlp, dim_mlp),
            )
            self.encoder_k.contrastive_head = nn.Sequential(
                nn.Linear(dim_mlp, dim_mlp),
                nn.BatchNorm1d(dim_mlp),
                nn.ReLU(),
                nn.Linear(dim_mlp, dim_mlp),
            )

        for pk, pq in zip(self.encoder_k.parameters(), self.encoder_q.parameters()):
            pk.data.copy_(pq.data)
            pk.requires_grad = False

        # FIFO negative key queue for momentum contrast
        self.register_buffer(
            "queue",
            F.normalize(torch.randn(config.queue_size, self.rep_dim), dim=1),
        )
        self.queue_ptr = 0

        # Widen classification head from struct_dim (256) to proto_dim (1,024) with zero-initialized semantic block
        with torch.no_grad():
            for enc in (self.encoder_q, self.encoder_k):
                orig = enc.classifier[-1]
                widened = nn.Linear(orig.in_features, config.proto_dim)
                widened.weight.zero_()
                widened.bias.zero_()
                widened.weight[: config.struct_dim].copy_(orig.weight)
                widened.bias[: config.struct_dim].copy_(orig.bias)
                widened.requires_grad_(orig.weight.requires_grad)
                enc.classifier[-1] = widened

        # Raw 2,209-term prototypes (normalized on compute device in forward/inference)
        self.register_buffer("raw_prototypes_T", torch.as_tensor(prototypes.T, dtype=torch.float32))
        self.n_seen = int(len(seen_indices))
        self.register_buffer("seen_indices", torch.as_tensor(seen_indices, dtype=torch.long))
        self._is_contiguous_seen = bool(
            np.array_equal(seen_indices, np.arange(self.n_seen, dtype=np.int64))
        )

    @torch.no_grad()
    def _momentum_update_key_encoder(self) -> None:
        m = self.config.momentum
        for pk, pq in zip(self.encoder_k.parameters(), self.encoder_q.parameters()):
            pk.data = pk.data * m + pq.data * (1.0 - m)
            pk.requires_grad = False

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor) -> None:
        n_keys = keys.size(0)
        q_size = self.config.queue_size
        if n_keys >= q_size:
            self.queue.copy_(keys[-q_size:].detach())
            self.queue_ptr = 0
            return
        end = self.queue_ptr + n_keys
        if end <= q_size:
            self.queue[self.queue_ptr:end] = keys.detach()
        else:
            first = q_size - self.queue_ptr
            self.queue[self.queue_ptr:] = keys[:first].detach()
            self.queue[:n_keys - first] = keys[first:].detach()
        self.queue_ptr = end % q_size

    def compute_losses(
        self,
        x_anchor: torch.Tensor,
        x_neighbors: torch.Tensor,
        y_seen_local: torch.Tensor,
        hierarchy_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute total loss and individual (L_CE, L_con, L_hie) components."""
        q_con, z_cls = self.encoder_q(x_anchor)
        q_con = F.normalize(q_con, dim=-1)

        # 1. Type-Type full-ontology signed hierarchy loss (L_hie) on 256-D structural block
        graph_unit = F.normalize(self.raw_prototypes_T[: self.config.struct_dim].float(), p=2, dim=0)
        fused_unit = F.normalize(self.raw_prototypes_T.float(), p=2, dim=0)

        z_struct = F.normalize(z_cls[:, : self.config.struct_dim], p=2, dim=-1)
        u_struct = z_struct @ graph_unit  # (B, 2209)
        w_pos = hierarchy_weights.clamp_min(0)
        w_neg = (-hierarchy_weights).clamp_min(0)
        loss_hie = (w_pos * (1 - u_struct) + w_neg * F.relu(u_struct)).sum(dim=-1).mean()

        # 2. Cell-Type classification loss (L_CE) over seen fixed prototypes
        z_norm = F.normalize(z_cls, p=2, dim=-1)
        seen_unit = fused_unit[:, : self.n_seen] if self._is_contiguous_seen else fused_unit[:, self.seen_indices]
        seen_logits = self.config.cosine_scale * (z_norm @ seen_unit)
        loss_ce = F.cross_entropy(seen_logits, y_seen_local)

        # 3. Cell-Cell neighbour-guided momentum contrastive loss (L_con)
        batch_size = x_anchor.size(0)
        c_nn = x_neighbors.size(0) // batch_size
        q_rep = q_con.unsqueeze(1)
        for _ in range(1, c_nn):
            q_rep = torch.cat([q_rep, q_con.unsqueeze(1)], dim=1)
        q_rep = q_rep.reshape(-1, q_con.size(1))

        with torch.no_grad():
            self._momentum_update_key_encoder()
            k_self = F.normalize(self.encoder_k.encode_contrastive(x_anchor), dim=1)
            k_nn = F.normalize(self.encoder_k.encode_contrastive(x_neighbors), dim=1)

        lam = self.config.neighbor_weight
        pos_self = (1 - lam) * torch.einsum("ic, ic -> i", [q_con, k_self]).unsqueeze(-1)
        pos_nn = (lam / c_nn) * torch.einsum("ic, ic -> i", [q_rep, k_nn]).unsqueeze(-1)
        pos_nn = pos_nn.reshape(-1, c_nn)
        pos_sim = torch.cat([pos_self, pos_nn], dim=1)
        neg_sim = torch.einsum("ic, jc -> ij", [q_con, self.queue.clone().detach()])

        temp = self.config.temperature
        loss_con = -(
            torch.logsumexp(pos_sim / temp, dim=1)
            - torch.logsumexp(neg_sim / temp, dim=1)
        ).mean()

        self._dequeue_and_enqueue(k_nn)

        total_loss = (
            self.config.beta_con * loss_con
            + self.config.gamma_hie * loss_hie
            + self.config.alpha_ce * loss_ce
        )
        return total_loss, loss_ce, loss_con, loss_hie

    @torch.inference_mode()
    def score_all_types(self, x: torch.Tensor) -> torch.Tensor:
        """Compute native full-vocabulary cosine scores s_{i,c} over all 2,209 prototypes."""
        fused_unit = F.normalize(self.raw_prototypes_T.float(), p=2, dim=0)
        z = F.normalize(self.encoder_q.encode_classification(x), p=2, dim=-1)
        return self.config.cosine_scale * (z @ fused_unit)
