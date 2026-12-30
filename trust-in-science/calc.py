"""Access to healthcare and trust in science, from the Wellcome Global Monitor 2026 public data set.
Usage: python3 calc.py path/to/Wellcome_022026_NEW_CHINA_PUBLIC_RELEASE.csv
Needs numpy, pandas and scipy. Writes results.json and access-and-trust.csv beside this file.
check.R repeats every estimate and margin with R's survey package.
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as T

SRC = Path(sys.argv[1]); HERE = Path(__file__).resolve().parent
EU = 'AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE'.split()
PLACES = {'United States': ['USA'], 'United Kingdom': ['GBR'], 'European Union': EU, 'Kenya': ['KEN'], 'Malawi': ['MWI'], 'South Africa': ['ZAF']}
TRUST, ACCESS, HOSP = 'WP19996', 'WP24325', 'WP21078'      # trust science; confident can access care; confidence in hospitals
BACKGROUND = ['AGE_COHORT', 'WP1219', 'WP3117', 'INCOME_5', 'DEGURBA']  # age, gender, education, income fifth, type of area

d = pd.read_csv(SRC, low_memory=False, encoding='utf-8-sig')
for c in d.columns:
    if c not in ('COUNTRY_ISO3', 'FIELD_DATE'): d[c] = pd.to_numeric(d[c], errors='coerce')
d['person'] = np.arange(len(d))

def variance(s, z, keep):
    """Taylor linearisation on the whole sample of a place. People outside the group being studied stay in the
    design with a score of zero, so the strata and clusters are the ones the survey used.
    Strata within country; clusters where the file gives them, otherwise people.
    A stratum with one cluster gets the average contribution of the others (the "average" rule in R's survey package)."""
    full = np.zeros(len(s)); full[keep] = z
    st = (s.COUNTRY_ISO3 + '_' + s.WP12258.astype(str)).values
    cl = np.where(s.WP12259.notna(), 'c' + s.WP12259.astype(str), 'p' + s.person.astype(str))
    g = pd.DataFrame({'st': st, 'cl': cl, 'z': full}).groupby(['st', 'cl']).z.sum().groupby(level=0).agg(['size', 'var'])
    here = g[g.index.isin(st[keep])]; many = here[here['size'] > 1]   # strata with nobody from the group add nothing
    v = (many['size'] * many['var']).sum() * len(here) / len(many)
    return v, int(g['size'].sum() - len(g))

def share(s, flag, keep):
    w = s.PROJWT.values[keep]; y = flag.astype(float).values[keep]
    p = (w * y).sum() / w.sum(); v, df = variance(s, w * (y - p) / w.sum(), keep)
    return 100 * p, 100 * T.ppf(.975, df) * v ** .5

def gap(full, keep, y, main, controls):
    """Weighted linear probability model. The coefficient on `main` is the gap in points.
    Returns the gap, its 95% margin and its two-sided p value."""
    s = full[keep]; y = y[keep]; main = main[keep]
    X = [np.ones(len(s)), main.astype(float).values]
    if s.COUNTRY_ISO3.nunique() > 1: controls = controls + ['COUNTRY_ISO3']   # compare people within the same country
    for c in controls: X += list(pd.get_dummies(s[c].fillna(-1).astype(str), drop_first=True).values.astype(float).T)
    X = np.column_stack(X); w = s.PROJWT.values; y = y.astype(float).values
    A = np.linalg.pinv((X * w[:, None]).T @ X); b = A @ (X.T @ (w * y))
    v, df = variance(full, (X @ A[:, 1]) * w * (y - X @ b), keep); m = T.ppf(.975, df) * v ** .5
    return 100 * b[1], 100 * m, float(2 * T.sf(abs(b[1]) / v ** .5, df))

w = d.PROJWT; g = lambda f, sub=True: float((w * f * sub).sum() / (w * sub).sum() * 100)
check = {'trust a lot, everyone': g(d[TRUST].eq(1)), 'trust a lot, among a lot of confidence in hospitals': g(d[TRUST].eq(1), d[HOSP].eq(1)),
         'trust a lot, among very confident of access': g(d[TRUST].eq(1), d[ACCESS].eq(1)),
         'a lot or some confidence in hospitals': g(d[HOSP].isin([1, 2])), 'very or somewhat confident of access': g(d[ACCESS].isin([1, 2]))}
out = {}
for name, iso in PLACES.items():
    s = d[d.COUNTRY_ISO3.isin(iso)]; assert s.COUNTRY_ISO3.nunique() == len(iso)
    y = s[TRUST].eq(1); m = s[ACCESS].isin([1, 2]); no = s[ACCESS].isin([3, 4]).values; yes = m.values; ok = yes | no   # any other trust answer, 'don't know' included, counts as not 'a lot'
    out[name] = {'n': len(s), 'n_yes': int(m.sum()), 'n_no': int(no.sum()),
                 'yes': share(s, y, yes), 'no': share(s, y, no),
                 'gap': gap(s, ok, y, m, []), 'background': gap(s, ok, y, m, BACKGROUND), 'hospital': gap(s, ok, y, m, BACKGROUND + [HOSP])}
# Holm's stricter test across the 12 gaps in the two charts: smallest p value against .05/12, the next against .05/11, and so on, stopping at the first miss.
tests = sorted((v[q][2], k, q) for k, v in out.items() for q in ('gap', 'hospital')); keep = True
for v in out.values(): v['holm'] = {}
for i, (p, k, q) in enumerate(tests):
    keep = keep and p <= .05 / (len(tests) - i); out[k]['holm'][q] = keep
json.dump({'sha256': hashlib.sha256(SRC.read_bytes()).hexdigest(), 'rows': len(d), 'check': check, 'places': out}, open(HERE / 'results.json', 'w'), indent=1)
rows = [[k, v['n'], v['n_yes'], v['n_no']] + [f'{x:.1f}' for q in ('yes', 'no', 'gap', 'background', 'hospital') for x in v[q][:2]]
        + [x for q in ('gap', 'hospital') for x in (f'{v[q][2]:.4f}' if v[q][2] >= .0001 else 'under 0.0001', 'yes' if v['holm'][q] else 'no')] for k, v in out.items()]
pd.DataFrame(rows, columns=['Place', 'People surveyed', 'Confident they can get care (people)', 'Not confident (people)'] + [a + b for a in (
    'Trust science a lot, confident (%)', 'Trust science a lot, not confident (%)', 'Gap (points)', 'Gap among people with similar backgrounds (points)',
    'Gap among people with similar backgrounds and the same confidence in hospitals (points)') for b in ('', ', 95% margin')] + [
    'Gap: p value', 'Gap: passes the stricter Holm test', 'Gap, similar backgrounds and hospital confidence: p value', 'Gap, similar backgrounds and hospital confidence: passes the stricter Holm test']).to_csv(HERE / 'access-and-trust.csv', index=False)
if __name__ == '__main__':
    for k, v in check.items(): print(f'{v:6.2f}  {k}')
    for k, v in out.items(): print(k, {a: ([round(float(x), 1) for x in b[:2]] + [round(x, 4) for x in b[2:]] if isinstance(b, tuple) else b) for a, b in v.items()})
