"""Compare the full training pool with the historical grouped Ridge table."""
import pandas as pd
import compare_models as spec


def main():
    folder = spec.root / 'results' / spec.models[1]
    old = pd.read_csv(spec.root / 'results/tables/baseline_metrics_grouped.csv')
    old = old[(old.model == 'ridge') & (old.feature_set == 'combined') &
              (old.partition == 'test') & (old.subset == 'all') &
              (old.n_train == max(spec.sizes)) & (old.n == 19452)]
    new = pd.read_csv(folder / 'alpha10_comparison.csv')
    new = new[new.n_train == max(spec.sizes)].copy()
    if set(old.target) != set(spec.units) or new.empty:
        raise ValueError('Missing historical grouped baseline or full-pool runs')
    history = old[['target','rmse']].rename(columns={'rmse':'previous_alpha10_rmse'})
    report = new.merge(history, on='target', validate='many_to_one')
    report['delta_vs_previous'] = report.tuned_rmse - report.previous_alpha10_rmse
    report.to_csv(folder / 'previous_baseline_comparison.csv', index=False)


if __name__ == '__main__':
    main()
