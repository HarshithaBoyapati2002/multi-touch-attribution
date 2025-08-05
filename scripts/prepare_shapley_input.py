import pandas as pd

# 1) Load raw sessions
df = pd.read_csv('../data/raw_sessions.csv', parse_dates=['timestamp'])

# 2) Sort chronologically
df = df.sort_values(by=['user_id', 'timestamp'])

# 3) Build journeys (exclude the 'conversion' marker from channels)
journeys = []
for user, group in df.groupby('user_id', sort=False):
    channels = [c for c in group['channel'].tolist() if c != 'conversion']
    if not channels:
        continue
    touchpoints = ' > '.join(channels)
    converted = 1 if 'purchase' in group['event'].values else 0
    journeys.append({'user_id': user, 'touchpoints': touchpoints, 'converted': converted})

# 4) Save journey-level data
journey_df = pd.DataFrame(journeys)
journey_df.to_csv('../data/journey_sessions.csv', index=False)
print(f" Wrote {len(journey_df)} journeys to data/journey_sessions.csv")
print(journey_df.head())
