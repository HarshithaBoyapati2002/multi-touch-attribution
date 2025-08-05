"""
Consolidate and compare attribution outputs from Markov, Shapley, and ML.
Produces:
- data/attribution_comparison.csv
"""

import pandas as pd
from pathlib import Path

data_dir = Path("../data")

# Load each method's output if available
dfs = []

markov_p = data_dir / "attribution_markov.csv"
if markov_p.exists():
    m = pd.read_csv(markov_p)
    m.columns = [c.lower() for c in m.columns]
    m = m.rename(columns={"removal_effect_percent": "markov_percent"})
    dfs.append(m)

shapley_p = data_dir / "attribution_shapley.csv"
if shapley_p.exists():
    s = pd.read_csv(shapley_p)
    s.columns = [c.lower() for c in s.columns]
    s = s.rename(columns={"shapley_value": "shapley_percent"})
    dfs.append(s)

# ML feature importance (aggregate channel signals)
ml_imp_p = data_dir / "ml_feature_importance.csv"
ml_map = {}
if ml_imp_p.exists():
    imp = pd.read_csv(ml_imp_p)
    # Map OHE features back to channels where possible and also bag__channel counts
    for _, r in imp.iterrows():
        f = r["feature"]
        w = abs(r["abs_coef"])
        if f.startswith("bag__"):
            ch = f.replace("bag__", "")
            ml_map[ch] = ml_map.get(ch, 0.0) + w
        # ignore first/last touch OHE in channel aggregation to keep apples-to-apples

    if ml_map:
        total = sum(ml_map.values()) or 1.0
        ml_df = pd.DataFrame(
            {"channel": list(ml_map.keys()), "ml_percent": [100 * v / total for v in ml_map.values()]}
        )
        dfs.append(ml_df)

# Merge
if not dfs:
    raise SystemExit("No inputs found to evaluate.")
from functools import reduce

comp = reduce(lambda l, r: pd.merge(l, r, on="channel", how="outer"), dfs).fillna(0.0)
comp["avg_percent"] = comp[
    [c for c in comp.columns if c.endswith("_percent")]
].mean(axis=1)

comp = comp.sort_values("avg_percent", ascending=False)

out_p = data_dir / "attribution_comparison.csv"
comp.to_csv(out_p, index=False)
print(comp)
