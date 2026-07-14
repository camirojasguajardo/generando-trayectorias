import pandas as pd, torch, time
from ukhls_gen.dataset import prepare_datasets
from ukhls_gen.gcvae import GCVAE, GCVAEConfig, GCVAETrainConfig, train_gcvae
from ukhls_gen.evaluation import coherence_report, generation_quality_report

dynamic = pd.read_parquet('data/processed/panel_v1_dynamic.parquet')
conditions = pd.read_parquet('data/processed/panel_v1_conditions.parquet')
prepared = prepare_datasets(dynamic, conditions)

test_ds = prepared.datasets['test']
test_batch = torch.utils.data.default_collate([test_ds[i] for i in range(len(test_ds))])

BEST = {'lr': 0.002, 'd_z': 16, 'beta_final': 0.3, 'anneal_epochs': 15, 'dim_feedforward': 64}
CONT_HEAD_HIDDEN = 64

def run_one(seed, k):
    torch.manual_seed(seed)
    config = GCVAEConfig(seq_len=15, d_model=64, n_heads=4, n_layers=2,
                          dim_feedforward=BEST['dim_feedforward'], d_z=BEST['d_z'], copula_rank=k,
                          cont_head_hidden=CONT_HEAD_HIDDEN)
    model = GCVAE(prepared.spec, prepared.cardinalities, config)
    tc = GCVAETrainConfig(max_epochs=80, lr=BEST['lr'], beta_final=BEST['beta_final'],
                           anneal_epochs=BEST['anneal_epochs'], patience=10, device='cpu')
    t0 = time.time()
    history = train_gcvae(model, prepared.datasets['train'], prepared.datasets['val'], tc)
    dt = time.time() - t0

    gen_cont, gen_cat = model.sample(test_batch['c_cont'], test_batch['c_cat'])
    coh = coherence_report(test_batch['x_cont'], test_batch['x_cont_mask'], gen_cont, prepared.spec)
    gq = generation_quality_report(test_batch['x_cont'], test_batch['x_cont_mask'], test_batch['x_cat'],
                                    gen_cont, gen_cat, prepared.spec, prepared.cardinalities)
    ghq_sat = float(coh['gen_corr'].loc['scghq1_dv', 'sclfsato'])
    cont_gap = float(gq.loc[prepared.spec.dynamic_continuous, 'gap'].mean())
    cat_gap = float(gq.loc[prepared.spec.dynamic_categorical, 'gap'].mean())
    gen_std_avg = float(gen_cont.std(dim=(0, 1)).mean())

    return {'k': k, 'cont_head_hidden': CONT_HEAD_HIDDEN, 'seed': seed, 'epochs': len(history['train']),
            'time_s': round(dt, 1), 'coherence_gap': round(coh['mean_abs_gap'], 3),
            'GHQ_satisf': round(ghq_sat, 3), 'cont_marginal_gap': round(cont_gap, 3),
            'cat_marginal_gap': round(cat_gap, 3), 'gen_std_avg': round(gen_std_avg, 3)}

results = []
for k in [2, 3]:
    for seed in [1, 2, 3, 4, 5]:
        r = run_one(seed, k)
        results.append(r)
        print(r)

df = pd.DataFrame(results)
df.to_csv('models/gcvae_combined_multiseed_results.csv', index=False)
print()
print(df.to_string(index=False))
