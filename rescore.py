"""Reproduce selected R1 checks and evaluate the R2 joint scenario on the archived candidates."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import erfinv

ROOT = Path(__file__).resolve().parent
TREF = 35.0 / 365.25
LAMBDA = 4.300734397560443
BOOT_SEED = 72031 + sum(map(ord, 's3_expected_category_b_regret'))
CAP = 100.0
# Each row specifies case, draws, offset, cover in mm, independent errors,
# constant sigma, order of random draws, and calibration factor.
CASES = [
    ('Table_4',      4000, 91000, 50, False, False, 'z_first', LAMBDA),
    ('Table_D3',      400,    17, 50, False, False, 'z_first', LAMBDA),
    ('Table_D2_65',   400,    17, 65, False, False, 'z_first', LAMBDA),
    ('F10_variable', 2000, 92000, 50, False, False, 'z_first', 4.3007),
    ('F10_constant', 2000, 92000, 50, False, True,  'z_first', 4.3007),
    ('F9_shared',    4000, 91000, 50, False, False, 'cs_first', LAMBDA),
    ('F9_independent',4000,91000, 50, True,  False, 'cs_first', LAMBDA),
    ('R2_joint',     4000, 91000, 65, True,  True,  'cs_first', LAMBDA),
]

def exposure(rng, n):
    cs = rng.lognormal(np.log(2.0), np.sqrt(np.log1p(0.30**2)), size=n)
    u = (0.60 - 0.20) / (2.0 - 0.20)
    common = u * (1.0 - u) / (0.15 / (2.0 - 0.20))**2 - 1
    cc = 0.20 + 1.80 * rng.beta(u * common, (1.0-u) * common, size=n)
    return cs, cc

def equivalent_years(d, m, cs, cc, cover):
    beta = np.clip(cc/np.maximum(cs,1e-12), 1e-6, 1-1e-6)
    z = np.maximum(np.abs(erfinv(1.0-beta)),1e-9)
    required = (cover/1000)**2 / (4.0*np.maximum(d,1e-20)*z**2) / (365.25*24*3600)
    power = (np.maximum(required-TREF,0)*(1-m)/(TREF**m) + TREF**(1-m))**(1/(1-m))
    return np.clip(np.where(required <= TREF, required, power), 1e-8, CAP)

def evaluate(df, case, sigma0, seed):
    name,n,offset,cover,independent,constant,order,lam = case
    rng = np.random.default_rng(offset + int(seed))
    if order == 'cs_first':
        cs,cc = exposure(rng, n)
    z = rng.standard_normal((len(df) if independent else 1, n))
    if order == 'z_first':
        cs,cc = exposure(rng,n)
    mu,sigma,m,gwp = (df[k].to_numpy()[:,None] for k in ['ngb_mu_log10','ngb_sigma_log10','m','gwp'])
    d = 10.0**(mu + lam*(sigma0 if constant else sigma)*z)*1e-12
    te = equivalent_years(d, m, cs, cc, cover)
    b = gwp/te
    union = b.min(axis=0)
    record = dict(case=name,seed=seed)
    counts = []
    for arm in ['mean','q10']:
        mask = (df.pool == arm).to_numpy()
        scores = b[mask]
        top = np.argsort(scores.mean(axis=1))[:10]
        record[arm] = (scores[top] - union).mean()
        if name == 'Table_D3':
            t = te[mask]
            counts.append([*np.histogram(t[t<CAP], bins=np.arange(0,101,10))[0],(t==CAP).sum()])
            record[arm+'_half'] = ((t==CAP).mean(axis=1) >= .5).mean()
    record['delta'] = record['q10']-record['mean']
    return record, counts

def summarize(df, case):
    name,n,offset,cover,independent,constant,order,lam = case
    d = df.delta.to_numpy()
    bs = 72031 + cover if name in ('Table_D3','Table_D2_65') else BOOT_SEED
    boot = np.random.default_rng(bs).choice(d, size=(20000,len(d)),replace=True).mean(axis=1)
    lo,hi = np.quantile(boot,[0.025,0.975])
    return dict(case=name, cover_mm=cover, draws=n, seeds=len(d),
                residuals='independent' if independent else 'shared',
                sigma='constant' if constant else 'variable', scale=lam,
                mean_regret=df['mean'].mean(), q10_regret=df.q10.mean(),
                q10_minus_mean=d.mean(), bootstrap_low=lo, bootstrap_high=hi,
                reduction_pct=-100*d.mean()/df['mean'].mean(), seeds_favoring_q10=(d<0).sum())

def main():
    data = pd.read_csv(ROOT/'rev2_matched_nsga2_pools.csv')
    assert data.groupby(['optimization_seed','pool']).size().eq(80).all()
    assert data.optimization_seed.nunique()==30 and len(data)==4800
    sigma0 = data.ngb_sigma_log10.median()
    print('Raw median sigma',sigma0,'Range of m',data.m.min(), data.m.max())
    groups = [(seed,grp.sort_values(['pool','local_id'])) for seed,grp in data.groupby('optimization_seed')]
    bins = np.zeros((2,11),dtype=int)
    records,summary = [],[]
    for case in CASES:
        rows=[]
        for seed,grp in groups:
            rec, counts = evaluate(grp, case, sigma0, seed)
            if counts:
                bins += np.array(counts)
            rows.append(rec)
        df = pd.DataFrame(rows)
        if case[0] == 'Table_D3':
            print('Proportions of candidate records reaching the cap in at least half of draws')
            print(df[['mean_half','q10_half']].mean())
            df[['seed','mean_half','q10_half']].to_csv(ROOT/'candidate_saturation.csv', index=False)
        records.append(df[['case','seed','mean','q10','delta']])
        summary.append(summarize(df,case))
    result = pd.DataFrame(summary)
    print(result.to_string(index=False))
    # R1 agreement checks for each audit at the reported precision.
    expected = [55.5, 54.9, 42.4, 55.6, 38.7, 55.2, 28.4]
    np.testing.assert_allclose(result.reduction_pct.iloc[:7].round(1),expected)
    np.testing.assert_equal(bins.sum(axis=1), np.array([960000,960000]))
    hist = pd.DataFrame(dict(years=[f'[{i},{i+10})' for i in range(0,100,10)]+['100'],
                             mean_count=bins[0],q10_count=bins[1],
                             mean_pct=bins[0]/9600,q10_pct=bins[1]/9600))
    print(hist.to_string(index=False))
    result.to_csv(ROOT/'r2_joint_summary.csv',index=False)
    pd.concat(records,ignore_index=True).to_csv(ROOT/'paired_seeds.csv',index=False)
    hist.to_csv(ROOT/'histogram.csv',index=False)

if __name__=='__main__':
    main()
