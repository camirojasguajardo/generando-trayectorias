import json, random
import pandas as pd, torch
from ukhls_gen.dataset import prepare_datasets
from ukhls_gen.gcvae import GCVAE, GCVAEConfig, GCVAETrainConfig, train_gcvae
from ukhls_gen.evaluation import coherence_report, generation_quality_report

RANK = 3
CONT_HEAD_HIDDEN = 64

dynamic = pd.read_parquet('data/processed/panel_v1_dynamic.parquet')
conditions = pd.read_parquet('data/processed/panel_v1_conditions.parquet')
prepared = prepare_datasets(dynamic, conditions)

val_ds = prepared.datasets['val']
val_batch = torch.utils.data.default_collate([val_ds[i] for i in range(len(val_ds))])

param_grid = {
    'lr': [5e-4, 1e-3, 2e-3],
    'd_z': [4, 8, 16],
    'beta_final': [0.3, 0.5, 0.8],
    'anneal_epochs': [10, 15, 20],
    'dim_feedforward': [64, 128, 256],
}

rng = random.Random(0)
results = []
for _trial in range(10):
    params = {k: rng.choice(v) for k, v in param_grid.items()}
    cfg = GCVAEConfig(seq_len=15, d_model=64, n_heads=4, n_layers=2,
                       dim_feedforward=params['dim_feedforward'], d_z=params['d_z'], copula_rank=RANK,
                       cont_head_hidden=CONT_HEAD_HIDDEN)
    model = GCVAE(prepared.spec, prepared.cardinalities, cfg)
    tc = GCVAETrainConfig(max_epochs=80, lr=params['lr'], beta_final=params['beta_final'],
                           anneal_epochs=params['anneal_epochs'], patience=10, device='cpu')
    history = train_gcvae(model, prepared.datasets['train'], prepared.datasets['val'], tc)
    val_loss = min(h['loss'] for h in history['val'])

    gen_cont, gen_cat = model.sample(val_batch['c_cont'], val_batch['c_cat'])
    coh = coherence_report(val_batch['x_cont'], val_batch['x_cont_mask'], gen_cont, prepared.spec)
    gq = generation_quality_report(val_batch['x_cont'], val_batch['x_cont_mask'], val_batch['x_cat'],
                                    gen_cont, gen_cat, prepared.spec, prepared.cardinalities)
    coherence_gap = float(coh['mean_abs_gap'])
    cont_gap = float(gq.loc[prepared.spec.dynamic_continuous, 'gap'].mean())
    cat_gap = float(gq.loc[prepared.spec.dynamic_categorical, 'gap'].mean())
    composite = coherence_gap + cont_gap + cat_gap

    r = {'params': params, 'val_loss': round(val_loss, 3), 'coherence_gap': round(coherence_gap, 3),
         'cont_marginal_gap': round(cont_gap, 3), 'cat_marginal_gap': round(cat_gap, 3),
         'composite': round(composite, 4)}
    results.append(r)
    print(r)

results.sort(key=lambda r: r['composite'])
with open('models/gcvae_rank3_deepheads_search.json', 'w') as f:
    json.dump(results, f, indent=2)

print('=== Rank 3 + cont_head_hidden=64: sorted by composite on VAL ===')
for r in results:
    print(r)
