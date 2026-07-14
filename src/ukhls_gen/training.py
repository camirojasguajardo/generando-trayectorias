# Training loop for CVAE: linear KL annealing (beta: 0 -> beta_final) to
# avoid posterior collapse, early stopping on validation ELBO.

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ukhls_gen.cvae import CVAE, correlation_penalty, cramer_wold_distance, cvae_loss, joint_representation, silverman_gamma


def kl_weight(step: int, anneal_steps: int, beta_final: float) -> float:
    """Linear ramp of beta from 0 to beta_final over `anneal_steps` optimizer steps."""
    if anneal_steps <= 0:
        return beta_final
    return beta_final * min(1.0, step / anneal_steps)


@dataclass
class TrainConfig:
    max_epochs: int = 100
    lr: float = 1e-3
    batch_size: int = 64
    beta_final: float = 1.0
    anneal_epochs: float = 20.0  # ramp beta to beta_final over this many epochs
    patience: int = 10  # epochs without validation improvement before stopping
    min_delta: float = 1e-4
    device: str = "cpu"
    corr_weight: float = 0.0  # weight for the cross-variable correlation penalty (v2, abandoned - see project notes); 0 = disabled
    normalize_corr_by_recon: bool = False  # scale the penalty by the batch's (detached) recon loss - see _weighted_corr_term
    cw_weight: float = 0.0  # weight for the Cramer-Wold joint-distribution penalty (v2.2); 0 = disabled
    cw_max_points: int = 200  # subsample pooled (person, wave) points to this many per step - CW cost is O(n^2)


def _move(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _correlation_term(
    model: CVAE, batch: dict[str, torch.Tensor], config: TrainConfig, target_corr: torch.Tensor | None, device: str
) -> torch.Tensor | None:
    """One fresh generation pass (prior z, real c) per batch, scored against
    a fixed real-data target correlation matrix - see `cvae.correlation_penalty`
    for why this needs an actual generation pass rather than reusing the
    batch's teacher-forced reconstruction. Returns None when disabled."""
    if config.corr_weight <= 0 or target_corr is None:
        return None
    z_prior = torch.randn(batch["c_cont"].shape[0], model.config.d_z, device=device)
    gen_cont, _gen_cat_logits = model.decode(z_prior, batch["c_cont"], batch["c_cat"])
    return correlation_penalty(gen_cont, target_corr)


def _weighted_corr_term(
    corr_pen: torch.Tensor | None, recon: torch.Tensor, config: TrainConfig
) -> torch.Tensor | None:
    """`corr_weight * corr_pen`, optionally rescaled by the batch's own
    (detached) reconstruction loss.

    Without normalization, `corr_weight` sets a *fixed* absolute scale for
    the penalty - but `corr_pen`'s natural magnitude (~0.01-0.03) is tiny
    next to `recon`'s (~3-4), and as training progresses and `recon` shrinks
    on its own, a fixed-scale penalty term becomes relatively *more*
    influential on the gradient even though its raw weight never changed.
    With `normalize_corr_by_recon=True`, the penalty is scaled by the
    current batch's `recon` (detached, so it's just a dynamic coefficient,
    not something the correlation term can shrink by degrading
    reconstruction) - `corr_weight` then means "spend roughly this fraction
    of the reconstruction budget on correlation matching", a scale that
    stays meaningful whether `recon` is 4 (early training) or 0.5 (late).
    """
    if corr_pen is None:
        return None
    scale = recon.detach() if config.normalize_corr_by_recon else 1.0
    return config.corr_weight * corr_pen * scale


def _cw_term(
    model: CVAE, batch: dict[str, torch.Tensor], config: TrainConfig, device: str
) -> torch.Tensor | None:
    """One fresh generation pass (prior z, real c), scored with the
    Cramer-Wold distance against the *same batch's* real (pidp, wave)
    observations - both pooled into (person, wave) points and represented as
    [continuous values, categorical one-hot/soft-probability blocks] so
    mixed data can be compared with a single distance. Returns None when disabled.
    """
    if config.cw_weight <= 0:
        return None
    z_prior = torch.randn(batch["c_cont"].shape[0], model.config.d_z, device=device)
    gen_cont, gen_cat_logits = model.decode(z_prior, batch["c_cont"], batch["c_cat"])
    gen_cont_flat = gen_cont.reshape(-1, gen_cont.shape[-1])
    gen_cat_blocks = [torch.softmax(lg, dim=-1).reshape(-1, lg.shape[-1]) for lg in gen_cat_logits]
    gen_repr = joint_representation(gen_cont_flat, gen_cat_blocks)

    real_cont_flat = batch["x_cont"].reshape(-1, batch["x_cont"].shape[-1])
    real_cat_flat = batch["x_cat"].reshape(-1, batch["x_cat"].shape[-1])
    real_cat_blocks = [
        F.one_hot(real_cat_flat[:, i], num_classes=lg.shape[-1]).float() for i, lg in enumerate(gen_cat_logits)
    ]
    real_repr = joint_representation(real_cont_flat, real_cat_blocks)

    n = min(gen_repr.shape[0], real_repr.shape[0], config.cw_max_points)
    idx_g = torch.randperm(gen_repr.shape[0], device=device)[:n]
    idx_r = torch.randperm(real_repr.shape[0], device=device)[:n]
    gamma = silverman_gamma(n)
    return cramer_wold_distance(real_repr[idx_r], gen_repr[idx_g], gamma)


@torch.no_grad()
def evaluate(
    model: CVAE, loader: DataLoader, beta: float, device: str,
    config: TrainConfig | None = None, target_corr: torch.Tensor | None = None,
) -> dict[str, float]:
    """Average loss/recon/mse/ce/kl(/corr_pen)(/cw_pen) over a full split,
    weighted by batch size. `config`/`target_corr` only needed when scoring
    the correlation penalty (CVAE v2) or the Cramer-Wold penalty (v2.2) -
    omit both for plain CVAE v1."""
    model.eval()
    totals = {"loss": 0.0, "recon": 0.0, "mse": 0.0, "ce": 0.0, "kl": 0.0, "corr_pen": 0.0, "cw_pen": 0.0}
    n = 0
    for batch in loader:
        batch = _move(batch, device)
        recon_cont, recon_cat_logits, mu, logvar = model(
            batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"]
        )
        loss, parts = cvae_loss(
            recon_cont,
            batch["x_cont"],
            batch["x_cont_mask"],
            recon_cat_logits,
            batch["x_cat"],
            mu,
            logvar,
            beta,
        )
        corr_pen = _correlation_term(model, batch, config, target_corr, device) if config is not None else None
        weighted_corr = _weighted_corr_term(corr_pen, parts["recon"], config) if config is not None else None
        if weighted_corr is not None:
            loss = loss + weighted_corr

        cw_pen = _cw_term(model, batch, config, device) if config is not None else None
        if cw_pen is not None:
            loss = loss + config.cw_weight * cw_pen

        bs = batch["x_cont"].shape[0]
        totals["loss"] += loss.item() * bs
        for k in ("recon", "mse", "ce", "kl"):
            totals[k] += parts[k].item() * bs
        totals["corr_pen"] += (corr_pen.item() if corr_pen is not None else 0.0) * bs
        totals["cw_pen"] += (cw_pen.item() if cw_pen is not None else 0.0) * bs
        n += bs
    return {k: v / n for k, v in totals.items()}


def train_cvae(
    model: CVAE, train_dataset: Dataset, val_dataset: Dataset, config: TrainConfig,
    target_corr: torch.Tensor | None = None,
) -> dict[str, list[dict[str, float]]]:
    """Train with Adam + linear KL annealing; early-stops on validation loss
    evaluated at the *final* beta (not the still-ramping one), so the metric
    used for early stopping is comparable across epochs. Restores the
    best-validation weights before returning.

    If `config.corr_weight > 0`, pass `target_corr` (a fixed real-data
    correlation matrix, e.g. from `evaluation.masked_correlation_matrix()`)
    and every training step also does a from-scratch generation pass (prior
    z + real c) penalized for drifting from it - this is CVAE v2. With the
    default `corr_weight=0`, behavior is identical to CVAE v1.
    """
    device = config.device
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    if target_corr is not None:
        target_corr = target_corr.to(device)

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
            recon_cont, recon_cat_logits, mu, logvar = model(
                batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"]
            )
            loss, parts = cvae_loss(
                recon_cont,
                batch["x_cont"],
                batch["x_cont_mask"],
                recon_cat_logits,
                batch["x_cat"],
                mu,
                logvar,
                beta,
            )
            corr_pen = _correlation_term(model, batch, config, target_corr, device)
            weighted_corr = _weighted_corr_term(corr_pen, parts["recon"], config)
            if weighted_corr is not None:
                loss = loss + weighted_corr

            cw_pen = _cw_term(model, batch, config, device)
            if cw_pen is not None:
                loss = loss + config.cw_weight * cw_pen

            loss.backward()
            optimizer.step()

        train_metrics = evaluate(model, train_loader, config.beta_final, device, config, target_corr)
        val_metrics = evaluate(model, val_loader, config.beta_final, device, config, target_corr)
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


def save_checkpoint(model: nn.Module, cardinalities: dict[str, int], path: str | Path) -> None:
    """Save weights + everything needed to reconstruct the model (class, config, spec, cardinalities).

    Model-agnostic: works for `CVAE` or `baseline.StepBaseline`, or any
    module built as `cls(spec, cardinalities, config)` with `.config`/`.spec`
    attributes.
    """
    torch.save(
        {
            "model_cls": type(model),
            "state_dict": model.state_dict(),
            "config": model.config,
            "spec": model.spec,
            "cardinalities": cardinalities,
        },
        path,
    )


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> nn.Module:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = ckpt["model_cls"](ckpt["spec"], ckpt["cardinalities"], ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model


@dataclass
class SearchResult:
    params: dict
    best_val_loss: float
    history: dict[str, list[dict[str, float]]]


def random_search(
    param_grid: dict[str, list],
    build_model_fn: Callable[[dict], tuple[nn.Module, object]],
    train_dataset: Dataset,
    val_dataset: Dataset,
    n_trials: int = 10,
    seed: int = 0,
    train_fn: Callable = train_cvae,
    **train_fn_kwargs,
) -> list[SearchResult]:
    """Randomly sample `n_trials` combos from param_grid, train each, return
    results sorted by best validation loss (ascending).

    `build_model_fn(params)` must construct a fresh `(model, train_config)`
    for a given hyperparameter combo - it owns the wiring to
    `PanelSpec`/cardinalities since those don't change across trials.
    `train_fn` defaults to `train_cvae`; pass `baseline.train_baseline` to
    search over the step-ahead baseline instead. Either training function
    must return a `history` dict with a `"val"` list of per-epoch metric
    dicts containing a `"loss"` key. Extra `**train_fn_kwargs` (e.g.
    `target_corr=...` for CVAE v2's correlation penalty) are passed straight
    through to every call of `train_fn`.
    """
    rng = random.Random(seed)
    results = []
    for _trial in range(n_trials):
        params = {k: rng.choice(v) for k, v in param_grid.items()}
        model, train_config = build_model_fn(params)
        history = train_fn(model, train_dataset, val_dataset, train_config, **train_fn_kwargs)
        best_val_loss = min(h["loss"] for h in history["val"])
        results.append(SearchResult(params=params, best_val_loss=best_val_loss, history=history))
    return sorted(results, key=lambda r: r.best_val_loss)
