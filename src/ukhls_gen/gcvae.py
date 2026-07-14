# Gaussian Copula VAE (Suh & Choi 2016, "Gaussian Copula Variational
# Autoencoders for Mixed Data", arXiv:1604.04960) - v2.1.
#
# Same encoder/latent/KL machinery as cvae.CVAE (see that file), but the
# decoder models the JOINT dependency between the 11 dynamic variables
# explicitly, via a Gaussian copula with a rank-k + diagonal covariance
# structure Psi = omega*I + A A^T (omega, A predicted per (person, wave) by
# the decoder; A is (D, k) instead of Suh & Choi's original rank-1 vector -
# a rank-1 copula can only capture one shared correlation "direction" among
# the D variables at once, rank-k lets it capture up to k simultaneously,
# at the cost of a k x k matrix inversion instead of a scalar one per step -
# still cheap for small k, via the Woodbury identity / matrix determinant
# lemma, so the full D x D matrix is never formed). Continuous variables keep a Gaussian
# marginal (now with a *learned* sigma, not fixed-variance MSE); categorical
# variables keep a categorical marginal (softmax, same as CVAE) but get
# pushed through a continuous-extension ("jittering") trick so they can
# participate in the same copula as the continuous variables.
#
# This attacks the coherence problem CVAE v1 showed (independent output
# heads can't make variables co-vary correctly when generating from
# scratch) from *inside* the generative process - the copula couples the
# variables before/during sampling - rather than v2's after-the-fact
# correlation penalty or v2.2's after-the-fact Cramer-Wold penalty, both of
# which only pressure the model from outside without changing how it
# generates.

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal
from torch.utils.data import DataLoader, Dataset

from ukhls_gen.cvae import MixedStepEncoder, _PositionalEmbedding, kl_divergence
from ukhls_gen.dataset import PanelSpec
from ukhls_gen.training import kl_weight

_STANDARD_NORMAL = Normal(0.0, 1.0)


@dataclass
class GCVAEConfig:
    seq_len: int = 15
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    d_z: int = 16
    cat_embed_dim: int = 8
    cond_cat_embed_dim: int = 8
    condition_encoder: bool = True
    min_sigma: float = 0.05  # floor on continuous-variable std, keeps normal scores from exploding
    min_omega: float = 1e-3  # floor on the copula's isotropic noise level
    copula_rank: int = 1  # k: how many simultaneous correlation "directions" the copula can capture
    cont_head_hidden: int = 0  # >0: give continuous mu/logsigma heads one extra hidden layer of this width


def _cont_head(config: "GCVAEConfig") -> nn.Module:
    if config.cont_head_hidden > 0:
        return nn.Sequential(
            nn.Linear(config.d_model, config.cont_head_hidden),
            nn.GELU(),
            nn.Linear(config.cont_head_hidden, 1),
        )
    return nn.Linear(config.d_model, 1)


class GCVAE(nn.Module):
    def __init__(self, spec: PanelSpec, cardinalities: dict[str, int], config: GCVAEConfig):
        super().__init__()
        self.spec = spec
        self.config = config

        n_cont = len(spec.dynamic_continuous)
        cat_cards = [cardinalities[v] for v in spec.dynamic_categorical]
        cond_n_cont = len(spec.condition_continuous)
        cond_cat_cards = [cardinalities[v] for v in spec.condition_categorical]
        self.d_total = n_cont + len(cat_cards)  # "D" in the paper: one copula dim per variable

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

        # marginal heads (same role as CVAE's, plus a learned sigma per continuous var)
        self.cont_mu_heads = nn.ModuleList(_cont_head(config) for _ in spec.dynamic_continuous)
        self.cont_logsigma_heads = nn.ModuleList(_cont_head(config) for _ in spec.dynamic_continuous)
        self.cat_heads = nn.ModuleList(nn.Linear(config.d_model, card) for card in cat_cards)

        # copula heads: Psi = omega*I + A A^T, one (omega, A) per (person, wave); A: (D, k)
        self.log_omega_head = nn.Linear(config.d_model, 1)
        self.a_head = nn.Linear(config.d_model, self.d_total * config.copula_rank)

    def encode(
        self, x_cont: torch.Tensor, x_cat: torch.Tensor, c_cont: torch.Tensor, c_cat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.feature_encoder(x_cont, x_cat)
        h = self.encoder_pos(h)
        h = self.encoder(h)
        pooled = h.mean(dim=1)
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
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Returns (mu, sigma, cat_logits, omega, A) - the marginal + copula
        parameters for every wave, not yet a sample. mu/sigma: (B,T,n_cont);
        cat_logits: list of (B,T,card); omega: (B,T); A: (B,T,D,k)."""
        c = self.condition_encoder(c_cont, c_cat)
        h0 = self.decoder_input(torch.cat([z, c], dim=-1))
        h = h0.unsqueeze(1).expand(-1, self.config.seq_len, -1)
        h = self.decoder_pos(h)
        h = self.decoder(h)

        mu = (
            torch.cat([head(h) for head in self.cont_mu_heads], dim=-1)
            if self.cont_mu_heads
            else h.new_zeros(h.shape[0], self.config.seq_len, 0)
        )
        log_sigma = (
            torch.cat([head(h) for head in self.cont_logsigma_heads], dim=-1)
            if self.cont_logsigma_heads
            else h.new_zeros(h.shape[0], self.config.seq_len, 0)
        )
        sigma = F.softplus(log_sigma) + self.config.min_sigma
        cat_logits = [head(h) for head in self.cat_heads]

        omega = F.softplus(self.log_omega_head(h).squeeze(-1)) + self.config.min_omega  # (B,T)
        a = self.a_head(h).reshape(h.shape[0], self.config.seq_len, self.d_total, self.config.copula_rank)
        return mu, sigma, cat_logits, omega, a

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor, c_cont: torch.Tensor, c_cat: torch.Tensor):
        mu_z, logvar_z = self.encode(x_cont, x_cat, c_cont, c_cat)
        z = self.reparameterize(mu_z, logvar_z)
        mu, sigma, cat_logits, omega, a = self.decode(z, c_cont, c_cat)
        return mu, sigma, cat_logits, omega, a, mu_z, logvar_z

    @torch.no_grad()
    def sample(self, c_cont: torch.Tensor, c_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate trajectories for a given profile c: samples z ~ N(0,I),
        then samples the 11 variables *jointly* through the copula (not
        independently per head) - returns (cont_samples, cat_indices), both
        already-decoded values (not logits), shapes (B,T,n_cont)/(B,T,n_cat).
        """
        z = torch.randn(c_cont.shape[0], self.config.d_z, device=c_cont.device)
        mu, sigma, cat_logits, omega, a = self.decode(z, c_cont, c_cat)
        b, t, d, k = a.shape

        # q ~ N(0, Psi) via the rank-k trick: q = sqrt(omega)*eps + A@eps0,
        # eps~N(0,I_D), eps0~N(0,I_k) => Cov(q) = omega*I + A A^T = Psi.
        eps = torch.randn(b, t, d, device=a.device)
        eps0 = torch.randn(b, t, k, device=a.device)
        q = omega.unsqueeze(-1).sqrt() * eps + torch.einsum("btdk,btk->btd", a, eps0)
        psi = (omega.unsqueeze(-1) + (a**2).sum(-1)).clamp(min=1e-8).sqrt()
        u = q / psi  # standard-normal marginals, jointly correlated: (B,T,D)

        n_cont = mu.shape[-1]
        u_cont, u_cat = u[..., :n_cont], u[..., n_cont:]

        cont_samples = mu + sigma * u_cont

        cat_samples = []
        for i, logits in enumerate(cat_logits):
            probs = F.softmax(logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            p = _STANDARD_NORMAL.cdf(u_cat[..., i]).clamp(1e-6, 1 - 1e-6)
            idx = torch.searchsorted(cumprobs.contiguous(), p.unsqueeze(-1).contiguous()).squeeze(-1)
            cat_samples.append(idx.clamp(max=probs.shape[-1] - 1))
        cat_samples = torch.stack(cat_samples, dim=-1)

        return cont_samples, cat_samples


def continuous_normal_score(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """u_i = (x_i - mu_i) / sigma_i using DETACHED mu, sigma - "inference for
    margins" (IFM) style: only the copula's own parameters (omega, a) get
    gradient from the copula term; mu/sigma get their gradient from the
    ordinary Gaussian-NLL marginal term instead."""
    return (x - mu.detach()) / sigma.detach().clamp(min=1e-4)


def categorical_normal_score(x_idx: torch.Tensor, probs: torch.Tensor, jitter: torch.Tensor) -> torch.Tensor:
    """Continuous-extension (jittering) of a discrete CDF, so a categorical
    variable can be pushed through Phi^-1 like a continuous one. `probs`
    (DETACHED, same IFM reasoning as above): (...,K) softmax probabilities.
    `x_idx`: (...) integer class index. `jitter`: (...) ~ Uniform(0,1), one
    fresh draw per training step."""
    probs = probs.detach()
    cumprobs = torch.cumsum(probs, dim=-1)
    below = torch.cat([torch.zeros_like(cumprobs[..., :1]), cumprobs[..., :-1]], dim=-1)
    cdf_below = torch.gather(below, -1, x_idx.unsqueeze(-1)).squeeze(-1)
    p_x = torch.gather(probs, -1, x_idx.unsqueeze(-1)).squeeze(-1)
    u_cdf = (cdf_below + (1 - jitter) * p_x).clamp(1e-4, 1 - 1e-4)
    return _STANDARD_NORMAL.icdf(u_cdf)


def copula_log_density(u: torch.Tensor, omega: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Per-(person,wave) log Gaussian-copula density (Suh & Choi 2016, eq.
    17-18, first three terms, generalized from their rank-1 Psi=omega*I+aa^T
    to rank-k Psi=omega*I+A A^T): Sum_i log(psi_i) - 1/2 log|Psi| -
    1/2 q^T(Psi^-1 - S^-1)q. Uses the matrix determinant lemma and the
    Woodbury identity so only a k x k matrix (not the full D x D Psi) is
    ever formed/inverted - reduces to the original rank-1 formulas at k=1.
    `u`: (B,T,D) normal scores (DETACHED). `omega`: (B,T). `a`: (B,T,D,k).
    Returns (B,T).
    """
    d, k = a.shape[-2], a.shape[-1]
    a_sq_sum = (a**2).sum(-1)  # (B,T,D), diag(A A^T)
    psi2 = omega.unsqueeze(-1) + a_sq_sum  # (B,T,D)
    psi = psi2.clamp(min=1e-8).sqrt()
    q = psi * u  # (B,T,D)

    AtA = torch.einsum("btdk,btdj->btkj", a, a)  # (B,T,k,k)
    eye_k = torch.eye(k, device=a.device, dtype=a.dtype)
    m = omega[..., None, None] * eye_k + AtA  # (B,T,k,k) = omega*I_k + A^T A

    log_det_m = torch.linalg.det(m).clamp(min=1e-12).log()
    log_det_psi = (d - k) * torch.log(omega.clamp(min=1e-8)) + log_det_m

    v = torch.einsum("btdk,btd->btk", a, q)  # A^T q, (B,T,k)
    m_inv_v = torch.linalg.solve(m, v.unsqueeze(-1)).squeeze(-1)  # (B,T,k)
    quad_psi_inv = ((q**2).sum(-1) - (v * m_inv_v).sum(-1)) / omega.clamp(min=1e-8)
    quad_s_inv = (u**2).sum(-1)  # q_i^2/psi_i^2 == u_i^2 by construction

    log_psi_sum = torch.log(psi).sum(-1)
    return log_psi_sum - 0.5 * log_det_psi - 0.5 * (quad_psi_inv - quad_s_inv)


def gcvae_loss(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    cat_logits: list[torch.Tensor],
    omega: torch.Tensor,
    a: torch.Tensor,
    x_cont: torch.Tensor,
    x_cont_mask: torch.Tensor,
    x_cat: torch.Tensor,
    mu_z: torch.Tensor,
    logvar_z: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Negative ELBO for GCVAE: continuous marginal Gaussian-NLL + categorical
    marginal cross-entropy + copula log-density term (coupling all 11
    variables) + beta * KL. Missing continuous cells are excluded from their
    NLL term (same masking convention as CVAE); categorical cells are never
    missing (explicit "missing" class), matching CVAE's cross-entropy.
    """
    b, t, n_cont = x_cont.shape
    n_cat = len(cat_logits)
    device = x_cont.device

    var = sigma**2
    nll_cont = 0.5 * torch.log(2 * torch.pi * var) + (x_cont - mu) ** 2 / (2 * var)
    mask = x_cont_mask.float()
    n_obs = mask.sum().clamp(min=1)
    cont_nll = (nll_cont * mask).sum() / n_obs if n_cont > 0 else x_cont.new_zeros(())

    if n_cat > 0:
        ce_terms = [
            F.cross_entropy(logits.reshape(b * t, -1), x_cat[..., i].reshape(b * t))
            for i, logits in enumerate(cat_logits)
        ]
        cat_nll = torch.stack(ce_terms).sum()
    else:
        cat_nll = x_cont.new_zeros(())

    jitter = torch.rand(b, t, n_cat, device=device)
    u_cont = continuous_normal_score(x_cont, mu, sigma) if n_cont > 0 else x_cont.new_zeros(b, t, 0)
    u_cat_parts = [
        categorical_normal_score(x_cat[..., i], F.softmax(cat_logits[i], dim=-1), jitter[..., i])
        for i in range(n_cat)
    ]  # each (B,T) -> stack to (B,T,n_cat) before concatenating with u_cont's (B,T,n_cont)
    u_cat = torch.stack(u_cat_parts, dim=-1) if u_cat_parts else x_cont.new_zeros(b, t, 0)
    u = torch.cat([u_cont, u_cat], dim=-1)

    copula_ll = copula_log_density(u, omega, a)
    copula_term = -copula_ll.mean()  # per (person, wave), same scale as cat_nll's per-cell mean

    recon = cont_nll + cat_nll + copula_term
    kl = kl_divergence(mu_z, logvar_z).mean()
    loss = recon + beta * kl
    return loss, {
        "recon": recon.detach(),
        "cont_nll": cont_nll.detach(),
        "cat_nll": cat_nll.detach(),
        "copula": copula_term.detach(),
        "kl": kl.detach(),
    }


@dataclass
class GCVAETrainConfig:
    max_epochs: int = 100
    lr: float = 1e-3
    batch_size: int = 64
    beta_final: float = 1.0
    anneal_epochs: float = 20.0
    patience: int = 10
    min_delta: float = 1e-4
    device: str = "cpu"


def _move(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_gcvae(model: GCVAE, loader: DataLoader, beta: float, device: str) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "recon": 0.0, "cont_nll": 0.0, "cat_nll": 0.0, "copula": 0.0, "kl": 0.0}
    n = 0
    for batch in loader:
        batch = _move(batch, device)
        mu, sigma, cat_logits, omega, a, mu_z, logvar_z = model(
            batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"]
        )
        loss, parts = gcvae_loss(
            mu, sigma, cat_logits, omega, a, batch["x_cont"], batch["x_cont_mask"], batch["x_cat"],
            mu_z, logvar_z, beta,
        )
        bs = batch["x_cont"].shape[0]
        totals["loss"] += loss.item() * bs
        for k in ("recon", "cont_nll", "cat_nll", "copula", "kl"):
            totals[k] += parts[k].item() * bs
        n += bs
    return {k: v / n for k, v in totals.items()}


def train_gcvae(
    model: GCVAE, train_dataset: Dataset, val_dataset: Dataset, config: GCVAETrainConfig
) -> dict[str, list[dict[str, float]]]:
    """Same Adam + linear-KL-annealing + early-stopping recipe as `training.train_cvae`."""
    device = config.device
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    anneal_steps = config.anneal_epochs * max(1, len(train_loader))
    history: dict[str, list[dict[str, float]]] = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    patience_left = config.patience
    step = 0

    for _epoch in range(config.max_epochs):
        model.train()
        for batch in train_loader:
            step += 1
            beta = kl_weight(step, anneal_steps, config.beta_final)
            batch = _move(batch, device)
            optimizer.zero_grad()
            mu, sigma, cat_logits, omega, a, mu_z, logvar_z = model(
                batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"]
            )
            loss, _parts = gcvae_loss(
                mu, sigma, cat_logits, omega, a, batch["x_cont"], batch["x_cont_mask"], batch["x_cat"],
                mu_z, logvar_z, beta,
            )
            loss.backward()
            optimizer.step()

        train_metrics = evaluate_gcvae(model, train_loader, config.beta_final, device)
        val_metrics = evaluate_gcvae(model, val_loader, config.beta_final, device)
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        if val_metrics["loss"] < best_val - config.min_delta:
            best_val = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            patience_left = config.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history
