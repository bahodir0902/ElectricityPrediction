from meteostat import Daily, Point
import pandas as pd
from datetime import datetime

df = pd.read_csv('./data/readings.csv', parse_dates=['reading_date'])
print(f"[BEFORE] Number of unique consumers: {len(df.groupby('consumer_id').nunique())}")
print(f"[BEFORE] Number of rows: {len(df)}")

df['year_month'] = df['reading_date'].dt.to_period('M')
df['actual_consumption'] = df.groupby('consumer_id')['reading'].diff()
df = df[df['actual_consumption'] > 0].copy()
df.dropna(inplace=True)

required_months = pd.period_range(start='2022-01', end='2024-12', freq='M')
required_months_set = set(required_months)
df = df.drop_duplicates(subset=['consumer_id', 'reading_date'])

consumers_to_months = df.groupby('consumer_id')['year_month'].agg(lambda x: set(x.unique()))
valid_consumers = consumers_to_months[
    consumers_to_months.apply(lambda months: required_months_set.issubset(months))
].index
df = df[df['consumer_id'].isin(valid_consumers)]
df.drop(['year_month', 'reading'], axis=1, inplace=True)


def interpolate_date(group):
    # 1) remember this consumer’s ID
    cid = group['consumer_id'].iloc[0]

    # 2) full date range
    start = group['reading_date'].min()
    end   = group['reading_date'].max()
    full_idx = pd.date_range(start, end, freq='D')

    # 3) re-index on the dates
    group = (
        group
        .set_index('reading_date')
        .reindex(full_idx)
    )

    # 4) scalar‑broadcast consumer_id
    group['consumer_id'] = cid

    # 5) interpolate consumption
    group['actual_consumption'] = (
        group['actual_consumption']
             .interpolate(method='time', limit=30 ,limit_area='inside')
    )

    # 6) reset index to get reading_date back as a column
    return (
        group
        .reset_index()
        .rename(columns={'index': 'reading_date'})
    )


df = (
    df
    .groupby('consumer_id', group_keys=False).apply(interpolate_date)
)



# summary = (
#     df
#     .groupby('consumer_id')['reading_date']
#     .agg(
#         first_reading = 'min',
#         last_reading  = 'max',
#         days_recorded = 'count'
#     )
#     # 3) Compute how many days *should* be in that span:
#     .assign(
#         expected_days = lambda d: (d['last_reading'] - d['first_reading']).dt.days + 1,
#         missing_days  = lambda d: d['expected_days'] - d['days_recorded']
#     )
# )
#
# # 4) If you just want to see which consumers still have any gap:
# gaps = summary[ summary['missing_days'] > 0 ]
#
# print(f"Consumers with gaps: {len(gaps)} / {len(summary)}")
# print(gaps.sort_values('missing_days', ascending=False).head(10))
# print(f"[AFTER] Number of unique consumers: {len(df.groupby('consumer_id').nunique())}")
# print(f"[AFTER] Number of rows: {len(df)}")



# Set location (example: Tashkent)
location = Point(41.2995, 69.2401)  # Tashkent lat/lon

start = datetime(2022, 1, 1)
end = datetime(2024, 12, 31)
data = Daily(location, start, end)
weather = data.fetch()
weather = weather.reset_index()[['time', 'tavg']]
weather.columns = ['reading_date', 'avg_temp']
weather['reading_date'] = pd.to_datetime(weather['reading_date'])
weather['reading_date'] = pd.to_datetime(weather['reading_date'])
df = pd.merge(df, weather, on='reading_date', how='left')


daily_temp = (
    df[['reading_date', 'avg_temp']]
      .drop_duplicates()
      .sort_values('reading_date')
      .reset_index(drop=True)
)

city = (
    df
    .groupby('reading_date')['actual_consumption']
    .sum()
    .reset_index(name='city_consumption')
)

city = city.merge(daily_temp, on="reading_date", how='left')
# city['cons_roll_mean_3d']  = city.set_index('reading_date')['city_consumption'].rolling('3D').mean().reset_index(drop=True)
# city['cons_roll_mean_7d']  = city.set_index('reading_date')['city_consumption'].rolling('7D').mean().reset_index(drop=True)
# city['cons_roll_mean_30d'] = city.set_index('reading_date')['city_consumption'].rolling('30D').mean().reset_index(drop=True)
#
# city['cons_roll_std_7d']  = city.set_index('reading_date')['city_consumption'].rolling('7D').std().reset_index(drop=True)
# city['cons_roll_std_30d'] = city.set_index('reading_date')['city_consumption'].rolling('30D').std().reset_index(drop=True)
#
# for lag in [1, 3, 7, 30]:
#     city[f'cons_lag_{lag}d'] = city['city_consumption'].shift(lag)
#
# # 7) Consumption target (lead) features
# for t in [1, 3, 7, 14, 30]:
#     city[f'cons_target_{t}d'] = city['city_consumption'].shift(-t)
#
# # 8) Temperature lag features
# for lag in [1, 3, 7, 14, 30]:
#     city[f'temp_lag_{lag}d'] = city['avg_temp'].shift(lag)
#
# # 9) Temperature rolling‐window stats
# city['temp_roll_mean_3d']  = city.set_index('reading_date')['avg_temp'].rolling('3D').mean().reset_index(drop=True)
# city['temp_roll_mean_7d']  = city.set_index('reading_date')['avg_temp'].rolling('7D').mean().reset_index(drop=True)
# city['temp_roll_mean_30d'] = city.set_index('reading_date')['avg_temp'].rolling('30D').mean().reset_index(drop=True)
#
# city['temp_roll_std_7d']  = city.set_index('reading_date')['avg_temp'].rolling('7D').std().reset_index(drop=True)
# city['temp_roll_std_30d'] = city.set_index('reading_date')['avg_temp'].rolling('30D').std().reset_index(drop=True)
#
# # 10) Temperature lead features (if you have future forecasts)
# city['target_temp_1d']  = city['avg_temp'].shift(-1)
# city['target_temp_3d']  = city['avg_temp'].shift(-3)
# city['target_temp_7d']  = city['avg_temp'].shift(-7)
# city['target_temp_14d']  = city['avg_temp'].shift(-14)
# city['target_temp_30d'] = city['avg_temp'].shift(-30)

city.to_csv("./data/dev/processed/city.csv", index=False)

for col in city.columns:
    if col.startswith(('cons_lag_','cons_roll_','temp_','cons_target_', 'target_')):
        pct = city[col].isna().mean() * 100
        print(f"{col}: {pct:.1f}% missing")

#
# high_percentile = df['actual_consumption'].quantile(0.95)  # Top 5%
# low_percentile = df['actual_consumption'].quantile(0.05)   # Bottom 5%
#
# print(f"High threshold (95th percentile): {high_percentile:.2f}")
# print(f"Low threshold (5th percentile): {low_percentile:.2f}")
#
# df_high_spikes_p = df[df['actual_consumption'] >= high_percentile]
# df_low_spikes_p = df[df['actual_consumption'] <= low_percentile]
#
# print(f"High consumption spikes (percentile): {len(df_high_spikes_p)} rows")
# print(f"Low consumption spikes (percentile): {len(df_low_spikes_p)} rows")
#
#
# print("\n=== SAVING FILES (Using Percentile Approach) ===")
#
# df_main = df[
#     (df['actual_consumption'] <= high_percentile) &
#     (df['actual_consumption'] >= low_percentile)
#     ]
# df_high_spikes_p.to_csv('./data/high_segment_interpolated.csv', index=False)
# df_low_spikes_p.to_csv('./data/low_segment_interpolated.csv', index=False)
# df_main.to_csv('./data/main_segment_interpolated.csv', index=False)

#


# df.to_csv("./data/interpolated_all_segments.csv", index=False)
# print("✅ Saved as interpolated_all_segments.csv")
