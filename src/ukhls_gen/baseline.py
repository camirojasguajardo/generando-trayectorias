# Step-ahead baseline: predicts wave t+1 from wave t (+ the fixed profile
# c), with a small MLP or single-layer GRU. No latent space, no attention
# over the full sequence - just a local one-step transition rule. Trained
# and scored with the *same* mixed-loss (MSE for continuous, cross-entropy
# for categorical) as the CVAE, on the same train/val/test split, so the
# comparison isolates what the CVAE's extra machinery (structured latent
# space, full-sequence self-attention) buys over simple step-by-step
# prediction.

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ukhls_gen.cvae import MixedStepEncoder, reconstruction_loss
from ukhls_gen.dataset import PanelSpec


@dataclass
class BaselineConfig:
    core: Literal["mlp", "gru"] = "gru"
    hidden_dim: int = 64
    cat_embed_dim: int = 8
    cond_cat_embed_dim: int = 8


class StepBaseline(nn.Module):
    def __init__(self, spec: PanelSpec, cardinalities: dict[str, int], config: BaselineConfig):
        super().__init__()
        self.spec = spec
        self.config = config

        n_cont = len(spec.dynamic_continuous)
        cat_cards = [cardinalities[v] for v in spec.dynamic_categorical]
        cond_n_cont = len(spec.condition_continuous)
        cond_cat_cards = [cardinalities[v] for v in spec.condition_categorical]

        self.feature_encoder = MixedStepEncoder(n_cont, cat_cards, config.cat_embed_dim, config.hidden_dim)
        self.condition_encoder = MixedStepEncoder(
            cond_n_cont, cond_cat_cards, config.cond_cat_embed_dim, config.hidden_dim
        )

        if config.core == "gru":
            self.core = nn.GRU(config.hidden_dim, config.hidden_dim, num_layers=1, batch_first=True)
        else:
            self.core = nn.Sequential(nn.Linear(config.hidden_dim, config.hidden_dim), nn.ReLU())

        combined_dim = config.hidden_dim * 2  # core output + condition embedding
        self.cont_heads = nn.ModuleList(nn.Linear(combined_dim, 1) for _ in spec.dynamic_continuous)
        self.cat_heads = nn.ModuleList(nn.Linear(combined_dim, card) for card in cat_cards)

    def _core_forward(self, h: torch.Tensor, hidden: torch.Tensor | None = None):
        """h: (B, T, hidden_dim). Returns (core_out, new_hidden); new_hidden is
        None for the MLP core, which has no state to carry between steps."""
        if self.config.core == "gru":
            core_out, new_hidden = self.core(h, hidden)
            return core_out, new_hidden
        return self.core(h), None

    def _heads(self, combined: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        recon_cont = (
            torch.cat([head(combined) for head in self.cont_heads], dim=-1)
            if self.cont_heads
            else combined.new_zeros(*combined.shape[:-1], 0)
        )
        recon_cat_logits = [head(combined) for head in self.cat_heads]
        return recon_cont, recon_cat_logits

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor, c_cont: torch.Tensor, c_cat: torch.Tensor):
        """Teacher-forced one-step-ahead prediction: uses waves 0..T-2 as
        inputs to predict waves 1..T-1 (targets are `x_cont[:,1:]`/`x_cat[:,1:]`).
        """
        h = self.feature_encoder(x_cont[:, :-1], x_cat[:, :-1])  # (B, T-1, hidden)
        core_out, _hidden = self._core_forward(h)
        c = self.condition_encoder(c_cont, c_cat)  # (B, hidden)
        c_expanded = c.unsqueeze(1).expand(-1, core_out.shape[1], -1)
        combined = torch.cat([core_out, c_expanded], dim=-1)
        return self._heads(combined)

    @torch.no_grad()
    def rollout(
        self,
        seed_cont: torch.Tensor,
        seed_cat: torch.Tensor,
        c_cont: torch.Tensor,
        c_cat: torch.Tensor,
        n_steps: int,
        sample: bool = True,
        residual_std: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively generate `n_steps` waves starting from a real/seed
        wave 1 (`seed_cont`/`seed_cat`, shape (B, n_cont)/(B, n_cat)).

        Categorical steps are sampled from the predicted class distribution
        (or argmax if `sample=False`); continuous steps are the model's point
        prediction plus Gaussian noise scaled by `residual_std` (per-variable
        std of the training residuals - pass None/zeros for a deterministic
        rollout, since the model itself only outputs a point estimate for
        continuous variables, not a distribution).
        """
        self.eval()
        c = self.condition_encoder(c_cont, c_cat)
        hidden = None
        cur_cont, cur_cat = seed_cont, seed_cat
        cont_traj, cat_traj = [cur_cont], [cur_cat]

        if residual_std is None:
            residual_std = torch.zeros(seed_cont.shape[-1], device=seed_cont.device)

        for _ in range(n_steps - 1):
            h = self.feature_encoder(cur_cont.unsqueeze(1), cur_cat.unsqueeze(1))  # (B,1,hidden)
            core_out, hidden = self._core_forward(h, hidden)
            combined = torch.cat([core_out.squeeze(1), c], dim=-1)
            pred_cont, pred_cat_logits = self._heads(combined)

            if sample:
                pred_cont = pred_cont + torch.randn_like(pred_cont) * residual_std
                pred_cat = torch.stack(
                    [torch.distributions.Categorical(logits=lg).sample() for lg in pred_cat_logits], dim=-1
                )
            else:
                pred_cat = torch.stack([lg.argmax(dim=-1) for lg in pred_cat_logits], dim=-1)

            cont_traj.append(pred_cont)
            cat_traj.append(pred_cat)
            cur_cont, cur_cat = pred_cont, pred_cat

        return torch.stack(cont_traj, dim=1), torch.stack(cat_traj, dim=1)


def step_loss(
    recon_cont: torch.Tensor,
    recon_cat_logits: list[torch.Tensor],
    x_cont: torch.Tensor,
    x_cont_mask: torch.Tensor,
    x_cat: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """MSE + cross-entropy on the t+1 targets (waves 1..T-1), via the same
    `reconstruction_loss` the CVAE uses - no KL term, there's no latent
    variable here."""
    mse, ce = reconstruction_loss(recon_cont, x_cont[:, 1:], x_cont_mask[:, 1:], recon_cat_logits, x_cat[:, 1:])
    loss = mse + ce
    return loss, {"mse": mse.detach(), "ce": ce.detach()}


@dataclass
class BaselineTrainConfig:
    max_epochs: int = 100
    lr: float = 1e-3
    batch_size: int = 64
    patience: int = 10
    min_delta: float = 1e-4
    device: str = "cpu"


def _move(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate_baseline(model: StepBaseline, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "mse": 0.0, "ce": 0.0}
    n = 0
    for batch in loader:
        batch = _move(batch, device)
        recon_cont, recon_cat_logits = model(batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"])
        loss, parts = step_loss(recon_cont, recon_cat_logits, batch["x_cont"], batch["x_cont_mask"], batch["x_cat"])
        bs = batch["x_cont"].shape[0]
        totals["loss"] += loss.item() * bs
        for k in ("mse", "ce"):
            totals[k] += parts[k].item() * bs
        n += bs
    return {k: v / n for k, v in totals.items()}


def train_baseline(
    model: StepBaseline, train_dataset: Dataset, val_dataset: Dataset, config: BaselineTrainConfig
) -> dict[str, list[dict[str, float]]]:
    """Adam + early stopping on validation loss. No KL annealing (no latent
    variable to worry about collapsing)."""
    device = config.device
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    history: dict[str, list[dict[str, float]]] = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    patience_left = config.patience

    for _epoch in range(config.max_epochs):
        model.train()
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad()
            recon_cont, recon_cat_logits = model(batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"])
            loss, _parts = step_loss(
                recon_cont, recon_cat_logits, batch["x_cont"], batch["x_cont_mask"], batch["x_cat"]
            )
            loss.backward()
            optimizer.step()

        train_metrics = evaluate_baseline(model, train_loader, device)
        val_metrics = evaluate_baseline(model, val_loader, device)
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


@dataclass
class Wave1Config:
    hidden_dim: int = 64
    cat_embed_dim: int = 8


class Wave1Model(nn.Module):
    """Predicts wave 1 (the 11 dynamic variables) from the profile `c` alone.

    Exists so the baseline's `rollout()` doesn't have to cheat by starting
    from a *real* wave 1 - `Wave1Model.sample(c)` invents one, same as the
    CVAE has to invent its whole trajectory from `c` + a random `z` with no
    real data at all. Chaining `Wave1Model.sample()` into
    `StepBaseline.rollout()` gives the baseline the same handicap.
    """

    def __init__(self, spec: PanelSpec, cardinalities: dict[str, int], config: Wave1Config):
        super().__init__()
        self.spec = spec
        self.config = config

        cat_cards = [cardinalities[v] for v in spec.dynamic_categorical]
        cond_n_cont = len(spec.condition_continuous)
        cond_cat_cards = [cardinalities[v] for v in spec.condition_categorical]

        self.condition_encoder = MixedStepEncoder(cond_n_cont, cond_cat_cards, config.cat_embed_dim, config.hidden_dim)
        self.cont_heads = nn.ModuleList(nn.Linear(config.hidden_dim, 1) for _ in spec.dynamic_continuous)
        self.cat_heads = nn.ModuleList(nn.Linear(config.hidden_dim, card) for card in cat_cards)

    def forward(self, c_cont: torch.Tensor, c_cat: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.condition_encoder(c_cont, c_cat).unsqueeze(1)  # (B, 1, hidden) - fake time dim, reuses reconstruction_loss as-is
        recon_cont = (
            torch.cat([head(h) for head in self.cont_heads], dim=-1)
            if self.cont_heads
            else h.new_zeros(h.shape[0], 1, 0)
        )
        recon_cat_logits = [head(h) for head in self.cat_heads]
        return recon_cont, recon_cat_logits

    @torch.no_grad()
    def sample(
        self, c_cont: torch.Tensor, c_cat: torch.Tensor, sample: bool = True, residual_std: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (cont, cat) each with the fake time dim squeezed out: (B, n_cont)/(B, n_cat)."""
        recon_cont, recon_cat_logits = self.forward(c_cont, c_cat)
        recon_cont, recon_cat_logits = recon_cont.squeeze(1), [lg.squeeze(1) for lg in recon_cat_logits]
        if not sample:
            cat = torch.stack([lg.argmax(dim=-1) for lg in recon_cat_logits], dim=-1)
            return recon_cont, cat
        if residual_std is None:
            residual_std = torch.zeros(recon_cont.shape[-1], device=recon_cont.device)
        cont = recon_cont + torch.randn_like(recon_cont) * residual_std
        cat = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in recon_cat_logits], dim=-1)
        return cont, cat


def wave1_loss(
    recon_cont: torch.Tensor,
    recon_cat_logits: list[torch.Tensor],
    x_cont: torch.Tensor,
    x_cont_mask: torch.Tensor,
    x_cat: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Same reconstruction_loss as the step baseline, scored only on wave 0 (index 0 = wave 1)."""
    mse, ce = reconstruction_loss(recon_cont, x_cont[:, 0:1], x_cont_mask[:, 0:1], recon_cat_logits, x_cat[:, 0:1])
    loss = mse + ce
    return loss, {"mse": mse.detach(), "ce": ce.detach()}


@torch.no_grad()
def evaluate_wave1(model: Wave1Model, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "mse": 0.0, "ce": 0.0}
    n = 0
    for batch in loader:
        batch = _move(batch, device)
        recon_cont, recon_cat_logits = model(batch["c_cont"], batch["c_cat"])
        loss, parts = wave1_loss(recon_cont, recon_cat_logits, batch["x_cont"], batch["x_cont_mask"], batch["x_cat"])
        bs = batch["x_cont"].shape[0]
        totals["loss"] += loss.item() * bs
        for k in ("mse", "ce"):
            totals[k] += parts[k].item() * bs
        n += bs
    return {k: v / n for k, v in totals.items()}


def train_wave1(
    model: Wave1Model, train_dataset: Dataset, val_dataset: Dataset, config: BaselineTrainConfig
) -> dict[str, list[dict[str, float]]]:
    """Same Adam + early-stopping recipe as `train_baseline`, scored on wave 1 only."""
    device = config.device
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    history: dict[str, list[dict[str, float]]] = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    patience_left = config.patience

    for _epoch in range(config.max_epochs):
        model.train()
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad()
            recon_cont, recon_cat_logits = model(batch["c_cont"], batch["c_cat"])
            loss, _parts = wave1_loss(recon_cont, recon_cat_logits, batch["x_cont"], batch["x_cont_mask"], batch["x_cat"])
            loss.backward()
            optimizer.step()

        train_metrics = evaluate_wave1(model, train_loader, device)
        val_metrics = evaluate_wave1(model, val_loader, device)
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


@torch.no_grad()
def continuous_residual_std(recon_cont: torch.Tensor, x_cont: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-variable std of (prediction - actual) over observed cells only.

    Used to inject noise when sampling continuous variables during
    generation - a point prediction alone would make every generated
    trajectory's continuous variables deterministic given `c` (and, for the
    baseline, the sampled discrete path), which understates how varied real
    trajectories are.
    """
    mask = mask.bool()
    stds = []
    for i in range(x_cont.shape[-1]):
        diff = (recon_cont[..., i] - x_cont[..., i])[mask[..., i]]
        stds.append(diff.std() if diff.numel() > 1 else diff.new_tensor(0.0))
    return torch.stack(stds)
