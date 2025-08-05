import pandas as pd
import numpy as np
import random
from collections import defaultdict

# ---- Config ----
N_SAMPLES = 300   # number of random permutations to average over (increase for stability)

# ---- Load journeys ----
df = pd.read_csv('../data/journey_sessions.csv')
df = df[df['touchpoints'].astype(str).str.strip().ne('')].copy()

# Channel universe (exclude any 'conversion' if present)
channels = sorted({
    c for path in df['touchpoints']
    for c in path.split(' > ')
    if c and c != 'conversion'
})
if not channels:
    print("No channels found.")
    raise SystemExit

# Pre-split journeys into sets for fast subset checks
paths = [set(p.split(' > ')) for p in df['touchpoints']]
converted = df['converted'].values
n = len(df)

# Value function: P(conv | subset present)
def v(subset):
    if not subset:
        return converted.mean()  # baseline
    mask = [subset.issubset(p) for p in paths]
    cnt = np.sum(mask)
    if cnt == 0:
        return 0.0
    return float(converted[mask].mean())

# ---- Monte Carlo Shapley ----
phi = defaultdict(float)
for _ in range(N_SAMPLES):
    perm = channels[:]  # random order of channels
    random.shuffle(perm)

    S = set()
    prev = v(S)
    for ch in perm:
        S_with = S | {ch}
        curr = v(S_with)
        marginal = curr - prev
        if marginal < 0:
            marginal = 0.0  # keep it simple & non-negative
        phi[ch] += marginal
        S = S_with
        prev = curr

# Average over samples
for ch in channels:
    phi[ch] /= N_SAMPLES

# Normalize to percentages summing to 100
total = sum(phi.values())
if total > 0:
    out = {ch: round(100.0 * val / total, 2) for ch, val in phi.items()}
else:
    out = {ch: 0.0 for ch in channels}

# Save & print
res = pd.DataFrame({'channel': list(out.keys()), 'shapley_value': list(out.values())})
res = res.sort_values('shapley_value', ascending=False).reset_index(drop=True)
res.to_csv('../data/attribution_shapley.csv', index=False)
print(res)
