import sys, json
import pandas as pd, torch
from ukhls_gen.dataset import prepare_datasets
from ukhls_gen.gcvae import GCVAE, GCVAEConfig, GCVAETrainConfig, train_gcvae
from ukhls_gen.training import random_search

rank = int(sys.argv[1])

dynamic = pd.read_parquet('data/processed/panel_v1_dynamic.parquet')
conditions = pd.read_parquet('data/processed/panel_v1_conditions.parquet')
prepared = prepare_datasets(dynamic, conditions)

param_grid = {
    'lr': [5e-4, 1e-3, 2e-3],
    'd_z': [4, 8, 16],
    'beta_final': [0.3, 0.5, 0.8],
    'anneal_epochs': [10, 15, 20],
    'dim_feedforward': [64, 128, 256],
}

def build_model(params):
    cfg = GCVAEConfig(seq_len=15, d_model=64, n_heads=4, n_layers=2,
                       dim_feedforward=params['dim_feedforward'], d_z=params['d_z'],
                       copula_rank=rank)
    model = GCVAE(prepared.spec, prepared.cardinalities, cfg)
    train_config = GCVAETrainConfig(max_epochs=80, lr=params['lr'], beta_final=params['beta_final'],
                                     anneal_epochs=params['anneal_epochs'], patience=10, device='cpu')
    return model, train_config

results = random_search(param_grid, build_model, prepared.datasets['train'], prepared.datasets['val'],
                         n_trials=10, seed=0, train_fn=train_gcvae)

out = [{'params': r.params, 'best_val_loss': r.best_val_loss} for r in results]
with open(f'models/gcvae_rank{rank}_search.json', 'w') as f:
    json.dump(out, f, indent=2)

print(f'=== Rank {rank} search results (sorted by val loss) ===')
for o in out:
    print(o)
