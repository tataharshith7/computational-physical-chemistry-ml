"""Compile one report from 20 model directories. Python 3.9+."""
from pathlib import Path
import csv, math, statistics as stats, sys
from itertools import product

root = Path(__file__).resolve().parent
models = (root/'models.txt').read_text().splitlines()
sizes = [500,2000,8000,32000,64000,90790]
seeds = [42,123,456,789,2026]
units = dict(zpve_kcal_mol='kcal/mol',cv_cal_mol_K='cal/(mol K)',dipole_D='D',gap_eV='eV',polarizability_bohr3='bohr³')
metrics = 'mae rmse r2 fit_s predict_ms_per_molecule peak_gb'.split()
fields = 'target n_train seed split train_hash eval_hash checkpoint_hash'.split()+metrics
splits = ['internal','external']

def record(folder, **row):
    if folder not in models or set(row)!=set(fields):
        raise ValueError('Check folder or metric names')
    path = root/'results'/folder/'metrics.csv'
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if not f.tell(): writer.writeheader()
        writer.writerow(row)

def compile_report():
    expected=set(product(units,sizes,seeds,splits))
    data, hashes = {}, {}
    def check(key,value):
        if not value or hashes.setdefault(key,value)!=value:
            raise ValueError(f'Missing or inconsistent fingerprint for {key}')
    lines=['# Molecular property benchmark','', '## Coverage','','Model | Evaluations out of 300','---|---:']
    for m in models:
        rows=data[m]={}
        path=root/'results'/m/'metrics.csv'
        if path.exists():
            with path.open() as f:
                for r in csv.DictReader(f):
                    t,n,s,p=k=r['target'],int(r['n_train']),int(r['seed']),r['split']
                    if k not in expected or k in rows: raise ValueError((m,k))
                    check(('train',n,s if n<90790 else 0),r['train_hash'])
                    check(('evaluation',p,t),r['eval_hash'])
                    check(('checkpoint',m,t,n,s),r['checkpoint_hash'])
                    v=[float(r[a]) for a in metrics]
                    if not all(map(math.isfinite,v)) or min(v[:2]+v[3:])<0 or v[2]>1.000001 or v[1]+1e-7<v[0]:
                        raise ValueError((m,k,v))
                    rows[k]=v
        lines.append(f'{m} | {len(rows)}')
    count=sum(map(len,data.values()))
    complete=count==6000
    lines[1:1]=['',f'**{"Complete" if complete else "Preliminary"}** · {count:,} of 6,000 evaluations.','',
        'Each row averages five seeds. Only complete seed groups appear. Tables are sorted by mean RMSE within each target, split and training size. Variation across seeds is descriptive. Deterministic repeats may coincide.',
        '', 'Compare GCN as a graph representation plus model. Other models use the combined descriptors. The internal test has been inspected previously. External results require a separate overlap audit.']
    for t,p,n in product(units,splits,reversed(sizes)):
        table=[]
        for m,rows in data.items():
            group=[rows.get((t,n,s,p)) for s in seeds]
            if None in group: continue
            a,b,c,d,e,f=list(zip(*group))
            fmt=lambda x: f'{stats.mean(x):.5g} ± {stats.stdev(x):.3g}'
            table.append((stats.mean(b),f'{m} | {fmt(a)} | {fmt(b)} | {fmt(c)} | {stats.mean(d):.3g} | {stats.mean(e):.3g} | {max(f):.3g}'))
        if table:
            lines+=['',f'## {t} ({units[t]}) · {p} · {n:,} training molecules','',
                    'Model | MAE ± SD | RMSE ± SD | R² ± SD | Fit s | ms/molecule | Max GB',
                    '---|---:|---:|---:|---:|---:|---:']+[x for _,x in sorted(table)]
    if '--final' in sys.argv and not complete:
        raise SystemExit(f'Incomplete: {6000-count} evaluations missing')
    out=root/'results'/'comparison.md'
    out.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(out,count)
if __name__=='__main__': compile_report()
