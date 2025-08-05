import pandas as pd
from collections import defaultdict
import numpy as np
import random

# Load raw session data
df = pd.read_csv('../data/raw_sessions.csv')

df = df.sort_values(by=['user_id', 'timestamp'])

# Build paths per user
user_paths = defaultdict(list)
for _, row in df.iterrows():
    user_paths[row['user_id']].append(row['channel'])

# Clean journeys (cut off anything after conversion)
paths = []
for journey in user_paths.values():
    path = []
    for ch in journey:
        if ch == 'conversion':
            path.append('conversion')
            break
        path.append(ch)
    if 'conversion' in path:
        paths.append(path)

# Build transition counts
transition_counts = defaultdict(lambda: defaultdict(int))
for path in paths:
    full_path = ['start'] + path
    for i in range(len(full_path)-1):
        transition_counts[full_path[i]][full_path[i+1]] += 1

# Convert to probabilities
transition_probs = {}
for from_node, to_dict in transition_counts.items():
    total = sum(to_dict.values())
    transition_probs[from_node] = {to_node: count / total for to_node, count in to_dict.items()}

# Removal effect calculation
def remove_channel_and_simulate(channel_to_remove, simulations=10):
    conversions = 0
    for path in paths:
        for _ in range(simulations):
            pruned_path = ['start'] + [ch for ch in path if ch != channel_to_remove]
            i = 0
            while i < len(pruned_path):
                current = pruned_path[i]
                next_step = transition_probs.get(current, {})
                if not next_step:
                    break
                next_node = random.choices(
                    population=list(next_step.keys()),
                    weights=list(next_step.values())
                )[0]
                if next_node == 'conversion':
                    conversions += 1
                    break
                i += 1
    return conversions / simulations


original_conversions = len(paths)
removal_effects = {}

for channel in set(df['channel'].unique()) - {'conversion'}:
    conversions_after_removal = remove_channel_and_simulate(channel)
    impact = (original_conversions - conversions_after_removal) / original_conversions
    removal_effects[channel] = round(impact * 100, 2)

# Save results
result_df = pd.DataFrame(list(removal_effects.items()), columns=['channel', 'removal_effect_percent'])
result_df.to_csv('../data/attribution_markov.csv', index=False)
print(result_df.sort_values(by='removal_effect_percent', ascending=False))
