# Compare the CVAE and the step-ahead baseline on equal footing: same test
# people, same loss functions, broken down per variable instead of summed,
# since the two models cover different scope (CVAE reconstructs all 15
# waves from the full sequence; the baseline only predicts wave t+1 from
# wave t, 14 transitions) and a single combined number would hide that.

from __future__ import annotations

from typing import Callable

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ukhls_gen.dataset import PanelSpec

PredictFn = Callable[[torch.nn.Module, dict], tuple[torch.Tensor, list[torch.Tensor]]]


def cvae_predict(model: torch.nn.Module, batch: dict) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Deterministic reconstruction: uses the posterior mean mu instead of a sampled z."""
    mu, _logvar = model.encode(batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"])
    return model.decode(mu, batch["c_cont"], batch["c_cat"])


def baseline_predict(model: torch.nn.Module, batch: dict) -> tuple[torch.Tensor, list[torch.Tensor]]:
    return model(batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"])


def _target_slices(batch: dict, predict_fn: PredictFn) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The baseline only predicts waves 1..T-1 (from waves 0..T-2); the CVAE
    predicts all T waves. Line up targets with whichever the model produced."""
    if predict_fn is baseline_predict:
        return batch["x_cont"][:, 1:], batch["x_cont_mask"][:, 1:], batch["x_cat"][:, 1:]
    return batch["x_cont"], batch["x_cont_mask"], batch["x_cat"]


@torch.no_grad()
def per_variable_test_metrics(
    model: torch.nn.Module,
    dataset: Dataset,
    spec: PanelSpec,
    predict_fn: PredictFn,
    device: str = "cpu",
    batch_size: int = 256,
) -> dict[str, float]:
    """MSE per continuous variable, cross-entropy per categorical variable,
    averaged over the whole dataset (weighted by observation count, not batch
    count, so the last partial batch doesn't get over/under-weighted)."""
    model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    sums = {v: 0.0 for v in spec.dynamic_continuous + spec.dynamic_categorical}
    counts = {v: 0.0 for v in spec.dynamic_continuous + spec.dynamic_categorical}

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        recon_cont, recon_cat_logits = predict_fn(model, batch)
        x_cont, x_cont_mask, x_cat = _target_slices(batch, predict_fn)

        for i, var in enumerate(spec.dynamic_continuous):
            mask = x_cont_mask[..., i].float()
            sq_err = (recon_cont[..., i] - x_cont[..., i]) ** 2
            sums[var] += (sq_err * mask).sum().item()
            counts[var] += mask.sum().item()

        for i, var in enumerate(spec.dynamic_categorical):
            logits = recon_cat_logits[i]
            b, t, k = logits.shape
            targets = x_cat[..., i].reshape(b * t)
            ce = F.cross_entropy(logits.reshape(b * t, k), targets, reduction="sum")
            sums[var] += ce.item()
            counts[var] += b * t

    return {var: sums[var] / counts[var] for var in sums if counts[var] > 0}


def categorical_marginal_gap(real: torch.Tensor, generated: torch.Tensor, n_categories: int) -> float:
    """Average total-variation distance between real and generated per-wave
    category distributions, across all waves (0 = identical distributions
    every wave, 1 = completely disjoint). `real`/`generated`: (N, T) int
    tensors of class indices for a single variable."""
    t = real.shape[1]
    tvds = []
    for wave in range(t):
        real_p = torch.bincount(real[:, wave], minlength=n_categories).float()
        gen_p = torch.bincount(generated[:, wave], minlength=n_categories).float()
        real_p /= real_p.sum()
        gen_p /= gen_p.sum()
        tvds.append(0.5 * (real_p - gen_p).abs().sum().item())
    return sum(tvds) / t


def continuous_marginal_gap(real: torch.Tensor, real_mask: torch.Tensor, generated: torch.Tensor) -> float:
    """Average |mean(real, observed cells only) - mean(generated)| per wave,
    in standardized units (same scale `dataset.py` trains on, so gaps are
    roughly comparable across continuous variables). `real`/`real_mask`/
    `generated`: (N, T) tensors for a single variable."""
    t = real.shape[1]
    gaps = []
    for wave in range(t):
        mask = real_mask[:, wave].bool()
        if mask.sum() == 0:
            continue
        gaps.append(abs(real[:, wave][mask].mean().item() - generated[:, wave].mean().item()))
    return sum(gaps) / len(gaps)


def generation_quality_report(
    real_cont: torch.Tensor,
    real_cont_mask: torch.Tensor,
    real_cat: torch.Tensor,
    gen_cont: torch.Tensor,
    gen_cat: torch.Tensor,
    spec: PanelSpec,
    cardinalities: dict[str, int],
) -> pd.DataFrame:
    """For every one of the 11 dynamic variables, how far the generated
    per-wave marginal distribution drifts from the real one, averaged across
    the 15 waves. Categorical variables get a total-variation distance
    (0-1); continuous variables get a mean-difference gap in standardized
    units - different scales, but both `0 = perfect match`, and both let you
    compare two *models* on the same variable directly.
    """
    rows = []
    for i, var in enumerate(spec.dynamic_categorical):
        gap = categorical_marginal_gap(real_cat[..., i], gen_cat[..., i], cardinalities[var])
        rows.append({"variable": var, "tipo": "categorica (TVD)", "gap": gap})
    for i, var in enumerate(spec.dynamic_continuous):
        gap = continuous_marginal_gap(real_cont[..., i], real_cont_mask[..., i], gen_cont[..., i])
        rows.append({"variable": var, "tipo": "continua (dif. medias, unidades estandarizadas)", "gap": gap})
    return pd.DataFrame(rows).set_index("variable")


def masked_correlation_matrix(cont: torch.Tensor, mask: torch.Tensor, var_names: list[str]) -> pd.DataFrame:
    """Pearson correlation matrix across continuous variables, pooling all
    (person, wave) observations. Each pair (i, j) only uses rows where both
    variables are observed (mask=True for both) - matters for real data
    (missingness); pass an all-True mask for generated data, which has none.

    This is what the per-variable marginal checks above miss entirely: they
    ask "does variable X look right on its own", not "do X and Y still move
    together the way they do in real trajectories" (e.g. does higher income
    still go with higher life satisfaction in generated data?).
    """
    n = cont.shape[-1]
    flat = cont.reshape(-1, n)
    flat_mask = mask.reshape(-1, n)
    corr = torch.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            valid = flat_mask[:, i] & flat_mask[:, j]
            if valid.sum() < 2:
                continue
            xi, xj = flat[valid, i], flat[valid, j]
            xi_c, xj_c = xi - xi.mean(), xj - xj.mean()
            denom = xi_c.norm() * xj_c.norm()
            r = (xi_c @ xj_c) / denom if denom > 0 else torch.tensor(0.0)
            corr[i, j] = corr[j, i] = r
    return pd.DataFrame(corr.numpy(), index=var_names, columns=var_names)


def correlation_gap(real_corr: pd.DataFrame, gen_corr: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Elementwise |real - generated| correlation difference, plus the mean
    absolute off-diagonal gap as a single summary number (0 = generated data
    preserves every pairwise relationship exactly)."""
    diff = (real_corr - gen_corr).abs()
    off_diag = ~pd.DataFrame(
        [[i == j for j in range(len(diff))] for i in range(len(diff))], index=diff.index, columns=diff.columns
    )
    return diff, float(diff.where(off_diag).stack().mean())


def conditional_mean_by_category(
    cat: torch.Tensor, cont: torch.Tensor, mask: torch.Tensor, n_categories: int
) -> torch.Tensor:
    """Mean of `cont` within each category of `cat`, pooling all (person,
    wave) observations where both are present. `cat`/`cont`/`mask`: same
    shape (any number of dims - gets flattened). Returns (n_categories,),
    NaN for categories with zero observed pairs."""
    cat_flat, cont_flat, mask_flat = cat.reshape(-1), cont.reshape(-1), mask.reshape(-1).bool()
    means = torch.full((n_categories,), float("nan"))
    for k in range(n_categories):
        sel = (cat_flat == k) & mask_flat
        if sel.sum() > 0:
            means[k] = cont_flat[sel].mean()
    return means


def coherence_report(
    real_cont: torch.Tensor,
    real_cont_mask: torch.Tensor,
    gen_cont: torch.Tensor,
    spec: PanelSpec,
) -> dict:
    """Real vs generated correlation matrix across the 7 continuous
    variables, plus a single summary number (mean absolute gap across all
    21 pairs). Checks whether the *relationships* between variables survive
    generation, not just each variable's own marginal distribution."""
    real_corr = masked_correlation_matrix(real_cont, real_cont_mask, spec.dynamic_continuous)
    gen_corr = masked_correlation_matrix(gen_cont, torch.ones_like(gen_cont, dtype=torch.bool), spec.dynamic_continuous)
    diff, mean_gap = correlation_gap(real_corr, gen_corr)
    return {"real_corr": real_corr, "gen_corr": gen_corr, "diff": diff, "mean_abs_gap": mean_gap}


@torch.no_grad()
def encode_dataset(
    model: torch.nn.Module, dataset: Dataset, device: str = "cpu", batch_size: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the CVAE encoder over every example in `dataset`. Returns (mu, logvar), each (N, d_z)."""
    model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    mus, logvars = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        mu, logvar = model.encode(batch["x_cont"], batch["x_cat"], batch["c_cont"], batch["c_cat"])
        mus.append(mu)
        logvars.append(logvar)
    return torch.cat(mus), torch.cat(logvars)


def aggregate_posterior_vs_prior(mu: torch.Tensor, logvar: torch.Tensor, seed: int = 0) -> dict:
    """Does the CVAE's *aggregate posterior* - one z sampled per real example,
    pooled over the whole dataset - actually fill the N(0,I) prior we sample
    from at generation time, or leave gaps a random z can land in?

    Reports, per latent dimension: the mean/std of the pooled z samples
    (should be ~0/~1 if well matched to the prior) and the average posterior
    std `E[sigma]` (how narrow/confident each individual example's posterior
    is - a low value means the encoder is very "sure" about each real
    example specifically, which is fine as long as those confident points
    still collectively spread out to cover the prior). Also returns a single
    summary number: the analytic KL divergence between a Gaussian fit to the
    pooled z samples and the true N(0,I) prior (0 = perfect match).
    """
    std = torch.exp(0.5 * logvar)
    gen = torch.Generator().manual_seed(seed)
    eps = torch.randn(mu.shape, generator=gen)
    z = mu + std * eps  # (N, d_z), one posterior sample per example

    mean_vec = z.mean(dim=0)
    cov = torch.cov(z.T)
    d_z = mu.shape[1]

    _sign, logdet = torch.linalg.slogdet(cov)
    kl = 0.5 * (torch.trace(cov) + mean_vec @ mean_vec - d_z - logdet).item()

    return {
        "z_samples": z,
        "mean_per_dim": mean_vec,
        "std_per_dim": cov.diag().sqrt(),
        "avg_posterior_std": std.mean(dim=0),
        "kl_aggregate_vs_prior": kl,
    }
