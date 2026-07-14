# Conditional VAE with a transformer self-attention encoder over waves and a
# non-autoregressive transformer decoder, for mixed continuous/categorical
# UKHLS trajectories (see dataset.PanelSpec for which variables are which).
#
# The condition vector c (baseline sex/age/ethnicity/education/region)
# conditions both the encoder (q(z|x,c)) and the decoder (p(x|z,c)): z is
# meant to capture the variation in a person's trajectory left over once
# their baseline sociodemographic profile is accounted for, which is what
# makes conditional generation under a chosen profile meaningful.

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ukhls_gen.dataset import PanelSpec


@dataclass
class CVAEConfig:
    seq_len: int = 15
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    d_z: int = 16
    cat_embed_dim: int = 8
    cond_cat_embed_dim: int = 8
    condition_encoder: bool = True  # q(z|x,c) vs q(z|x); decoder is always conditioned on c


class MixedStepEncoder(nn.Module):
    """Continuous scalars + categorical embeddings -> one dense vector."""

    def __init__(self, n_cont: int, cat_cardinalities: list[int], cat_embed_dim: int, out_dim: int):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(card, cat_embed_dim) for card in cat_cardinalities)
        in_dim = n_cont + len(cat_cardinalities) * cat_embed_dim
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_cont] if x_cont.shape[-1] > 0 else []
        parts += [emb(x_cat[..., i]) for i, emb in enumerate(self.embeddings)]
        h = torch.cat(parts, dim=-1)
        return self.proj(h)


class _PositionalEmbedding(nn.Module):
    def __init__(self, seq_len: int, d_model: int):
        super().__init__()
        self.pos = nn.Embedding(seq_len, d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(h.shape[1], device=h.device)
        return h + self.pos(positions)


class CVAE(nn.Module):
    def __init__(self, spec: PanelSpec, cardinalities: dict[str, int], config: CVAEConfig):
        super().__init__()
        self.spec = spec
        self.config = config

        n_cont = len(spec.dynamic_continuous)
        cat_cards = [cardinalities[v] for v in spec.dynamic_categorical]
        cond_n_cont = len(spec.condition_continuous)
        cond_cat_cards = [cardinalities[v] for v in spec.condition_categorical]

        self.feature_encoder = MixedStepEncoder(n_cont, cat_cards, config.cat_embed_dim, config.d_model)
        self.encoder_pos = _PositionalEmbedding(config.seq_len, config.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)

        # shared between q(z|x,c) and p(x|z,c): same baseline-profile embedding either way
        self.condition_encoder = MixedStepEncoder(
            cond_n_cont, cond_cat_cards, config.cond_cat_embed_dim, config.d_model
        )

        pooled_dim = config.d_model + (config.d_model if config.condition_encoder else 0)
        self.to_mu = nn.Linear(pooled_dim, config.d_z)
        self.to_logvar = nn.Linear(pooled_dim, config.d_z)

        self.decoder_input = nn.Linear(config.d_z + config.d_model, config.d_model)
        self.decoder_pos = _PositionalEmbedding(config.seq_len, config.d_model)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=config.n_layers)

        self.cont_heads = nn.ModuleList(nn.Linear(config.d_model, 1) for _ in spec.dynamic_continuous)
        self.cat_heads = nn.ModuleList(nn.Linear(config.d_model, card) for card in cat_cards)

    def encode(
        self, x_cont: torch.Tensor, x_cat: torch.Tensor, c_cont: torch.Tensor, c_cat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.feature_encoder(x_cont, x_cat)
        h = self.encoder_pos(h)
        h = self.encoder(h)
        pooled = h.mean(dim=1)  # mean-pool over waves -> (B, d_model)
        if self.config.condition_encoder:
            c = self.condition_encoder(c_cont, c_cat)
            pooled = torch.cat([pooled, c], dim=-1)
        return self.to_mu(pooled), self.to_logvar(pooled)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(
        self, z: torch.Tensor, c_cont: torch.Tensor, c_cat: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        c = self.condition_encoder(c_cont, c_cat)  # (B, d_model)
        h0 = self.decoder_input(torch.cat([z, c], dim=-1))  # (B, d_model)
        h = h0.unsqueeze(1).expand(-1, self.config.seq_len, -1)  # broadcast across waves
        h = self.decoder_pos(h)
        h = self.decoder(h)
        recon_cont = (
            torch.cat([head(h) for head in self.cont_heads], dim=-1)
            if self.cont_heads
            else h.new_zeros(h.shape[0], self.config.seq_len, 0)
        )
        recon_cat_logits = [head(h) for head in self.cat_heads]
        return recon_cont, recon_cat_logits

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor, c_cont: torch.Tensor, c_cat: torch.Tensor):
        mu, logvar = self.encode(x_cont, x_cat, c_cont, c_cat)
        z = self.reparameterize(mu, logvar)
        recon_cont, recon_cat_logits = self.decode(z, c_cont, c_cat)
        return recon_cont, recon_cat_logits, mu, logvar

    @torch.no_grad()
    def sample(self, c_cont: torch.Tensor, c_cat: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Generate trajectories for a given profile c, sampling z ~ N(0,I)."""
        z = torch.randn(c_cont.shape[0], self.config.d_z, device=c_cont.device)
        return self.decode(z, c_cont, c_cat)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x,c) || N(0,I)) per example, shape (B,)."""
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def reconstruction_loss(
    recon_cont: torch.Tensor,
    x_cont: torch.Tensor,
    x_cont_mask: torch.Tensor,
    recon_cat_logits: list[torch.Tensor],
    x_cat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(mse, cross_entropy): MSE only over observed continuous cells (masked);
    cross-entropy over all categorical cells, since "missing" is itself an
    explicit class there rather than something to hide from the loss."""
    if recon_cont.shape[-1] > 0:
        mask = x_cont_mask.float()
        sq_err = (recon_cont - x_cont) ** 2
        mse = (sq_err * mask).sum() / mask.sum().clamp(min=1)
    else:
        mse = recon_cont.new_zeros(())

    if recon_cat_logits:
        ce_terms = []
        for i, logits in enumerate(recon_cat_logits):
            b, t, k = logits.shape
            ce_terms.append(F.cross_entropy(logits.reshape(b * t, k), x_cat[..., i].reshape(b * t)))
        ce = torch.stack(ce_terms).sum()
    else:
        ce = mse.new_zeros(())

    return mse, ce


def cvae_loss(
    recon_cont: torch.Tensor,
    x_cont: torch.Tensor,
    x_cont_mask: torch.Tensor,
    recon_cat_logits: list[torch.Tensor],
    x_cat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Negative ELBO = reconstruction (MSE + cross-entropy) + beta * KL."""
    mse, ce = reconstruction_loss(recon_cont, x_cont, x_cont_mask, recon_cat_logits, x_cat)
    recon = mse + ce
    kl = kl_divergence(mu, logvar).mean()
    loss = recon + beta * kl
    return loss, {"recon": recon.detach(), "mse": mse.detach(), "ce": ce.detach(), "kl": kl.detach()}


def differentiable_correlation_matrix(cont: torch.Tensor) -> torch.Tensor:
    """Pearson correlation matrix across continuous variables - differentiable,
    no missingness handling (meant for complete, freshly-*generated* batches,
    where there's no such thing as a missing cell). `cont`: (..., n_cont).
    Returns (n_cont, n_cont).
    """
    flat = cont.reshape(-1, cont.shape[-1])
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (centered.shape[0] - 1)
    std = torch.sqrt(torch.diagonal(cov).clamp(min=1e-8))
    return cov / (std.unsqueeze(0) * std.unsqueeze(1))


def correlation_penalty(gen_cont: torch.Tensor, target_corr: torch.Tensor) -> torch.Tensor:
    """Mean squared gap (off-diagonal only) between a generated batch's
    correlation matrix and a fixed target (computed once from real data).

    This is the piece the plain reconstruction+KL loss can't reach: MSE/CE
    are scored on *reconstructions* of real examples (teacher-forced, so
    correlations come along for free), but nothing in the standard ELBO ever
    scores what happens when the model generates *from scratch* (prior
    z, no real data) - which is exactly where cross-variable coherence was
    observed to break down (see the CVAE v1 coherence check).
    """
    gen_corr = differentiable_correlation_matrix(gen_cont)
    n = gen_corr.shape[0]
    off_diag = ~torch.eye(n, dtype=torch.bool, device=gen_corr.device)
    return ((gen_corr - target_corr)[off_diag] ** 2).mean()


# --- Cramer-Wold distance (Knop, Tabor, Spurek, Podolak, Mazur, Jastrzebski,
# "Cramer-Wold AutoEncoder", JMLR 2020) - a closed-form distance between two
# point clouds in R^D, used here (v2.2) as an alternative to the correlation
# penalty above: instead of matching only the *linear correlation matrix* of
# a from-scratch-generated batch to the real one, it matches their *full
# joint distribution* (all moments, via all 1-D projections, summed
# analytically - no direction sampling needed, unlike sliced-Wasserstein).


def phi_D(s: torch.Tensor, d: int) -> torch.Tensor:
    """Closed-form approximation of phi_D(s) = 1F1(1/2; d/2; -s) (Kummer's
    confluent hypergeometric function) - Knop et al. 2020, Proposition 4,
    valid for d>=20. Checked numerically against the exact
    scipy.special.hyp1f1 at d=41 (our case, 7 continuous + one-hot
    categoricals): max relative error ~0.5% for s in [0, 50].
    """
    return (1 + 4 * s / (2 * d - 3)) ** -0.5


def silverman_gamma(n: int) -> float:
    """Silverman's rule-of-thumb bandwidth for Gaussian kernel smoothing of n points."""
    return (4 / (3 * n)) ** 0.4


def cramer_wold_distance(x: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    """Squared Cramer-Wold distance between two equal-sized point clouds
    x, y: (N, D) - closed form (Knop et al. 2020, Theorem 1), no sampling
    over projection directions needed. Lower = the two point clouds' full
    joint distributions look more alike (not just their means/covariances).
    """
    n, d = x.shape
    xx = torch.cdist(x, x) ** 2
    yy = torch.cdist(y, y) ** 2
    xy = torch.cdist(x, y) ** 2
    sum_x = phi_D(xx / (4 * gamma), d).sum()
    sum_y = phi_D(yy / (4 * gamma), d).sum()
    sum_xy = phi_D(xy / (4 * gamma), d).sum()
    norm = 2 * n * n * (torch.pi * gamma) ** 0.5
    return (sum_x + sum_y - 2 * sum_xy) / norm


def joint_representation(cont: torch.Tensor, cat_blocks: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate continuous values with categorical one-hot (real data) or
    soft-probability (generated data, so gradients can flow without
    Gumbel-softmax) blocks into one (N, D) point cloud - lets mixed data be
    compared with a single distance in R^D."""
    return torch.cat([cont, *cat_blocks], dim=-1)
