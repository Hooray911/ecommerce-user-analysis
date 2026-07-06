# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from datetime import datetime

path = r"D:\vibecoding_workspace\Claude_Code\淘宝用户行为分析\UserBehavior.csv"
cols = ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']

print("Loading data (385MB, this may take a minute)...")
df = pd.read_csv(path, names=cols, header=None)

print("=" * 60)
print("1. Basic Info")
print("=" * 60)
print(f"Total rows: {len(df):,}")
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
print(f"\nColumn dtypes:")
print(df.dtypes)

print("\n" + "=" * 60)
print("2. Null Value Check")
print("=" * 60)
null_counts = df.isnull().sum()
for col in df.columns:
    pct = null_counts[col] / len(df) * 100
    print(f"  {col}: nulls={null_counts[col]}, ratio={pct:.4f}%")
total_null_rows = df.isnull().any(axis=1).sum()
print(f"  Rows with any null: {total_null_rows:,}")

print("\n" + "=" * 60)
print("3. Duplicate Check")
print("=" * 60)
dup_rows = df.duplicated().sum()
print(f"  Fully duplicated rows: {dup_rows:,} ({dup_rows/len(df)*100:.4f}%)")
dup_user_ts = df.duplicated(subset=['user_id', 'timestamp']).sum()
print(f"  Same user+timestamp dup: {dup_user_ts:,} ({dup_user_ts/len(df)*100:.4f}%)")

print("\n" + "=" * 60)
print("4. Behavior Type Distribution")
print("=" * 60)
bt = df['behavior_type'].value_counts()
for k, v in bt.items():
    print(f"  {k}: {v:,} ({v/len(df)*100:.2f}%)")
valid_types = {'pv', 'fav', 'cart', 'buy'}
invalid_bt = df[~df['behavior_type'].isin(valid_types)]
print(f"  Invalid behavior types: {len(invalid_bt):,}")
if len(invalid_bt) > 0:
    print(invalid_bt['behavior_type'].value_counts().to_string())

print("\n" + "=" * 60)
print("5. Timestamp Sanity Check")
print("=" * 60)
ts_min = df['timestamp'].min()
ts_max = df['timestamp'].max()
print(f"  Timestamp min: {ts_min}")
print(f"  Timestamp max: {ts_max}")
# Try to convert to readable date, handle errors
try:
    print(f"  Min date: {datetime.fromtimestamp(ts_min)}")
except Exception as e:
    print(f"  Min date (conversion error): {e}")
try:
    print(f"  Max date: {datetime.fromtimestamp(ts_max)}")
except Exception as e:
    print(f"  Max date (conversion error): {e}")

ts_zero = (df['timestamp'] <= 0).sum()
print(f"  Timestamp <= 0: {ts_zero:,}")
ts_neg = (df['timestamp'] < 0).sum()
print(f"  Negative timestamps: {ts_neg:,}")
# Check for very large timestamps
ts_large = df[df['timestamp'] > 2147483647]
print(f"  Timestamp > 2038-01-19 (int32 overflow): {len(ts_large):,}")

# Show some sample timestamp values
print(f"\n  Sample timestamp values:")
print(df['timestamp'].describe())

# Check timestamp distribution by module
print(f"\n  Timestamp mod 86400 distribution (seconds in day):")
ts_mod = df['timestamp'] % 86400
print(ts_mod.describe())

print("\n" + "=" * 60)
print("6. ID Fields Range Check")
print("=" * 60)
for col in ['user_id', 'item_id', 'category_id']:
    zeros = (df[col] == 0).sum()
    negs = (df[col] < 0).sum()
    print(f"  {col}: min={df[col].min():,}, max={df[col].max():,}, zeros={zeros:,}, negatives={negs:,}")

print("\n" + "=" * 60)
print("7. Summary Statistics")
print("=" * 60)
print(f"  Unique users: {df['user_id'].nunique():,}")
print(f"  Unique items: {df['item_id'].nunique():,}")
print(f"  Unique categories: {df['category_id'].nunique():,}")
buy_count = (df['behavior_type'] == 'buy').sum()
buy_users = df[df['behavior_type'] == 'buy']['user_id'].nunique()
print(f"  Buy records: {buy_count:,} ({buy_count/len(df)*100:.4f}%)")
print(f"  Buy users: {buy_users:,} ({buy_users/df['user_id'].nunique()*100:.2f}%)")

print("\n" + "=" * 60)
print("8. Behavior Logic Check")
print("=" * 60)
user_behaviors = df.groupby('user_id')['behavior_type'].apply(set)
buy_no_pv = user_behaviors.apply(lambda x: 'buy' in x and 'pv' not in x).sum()
print(f"  Users with 'buy' but no 'pv': {buy_no_pv:,}")

bv_counts = df.groupby('user_id')['behavior_type'].value_counts().unstack(fill_value=0)
print(f"  Avg actions per user: {len(df)/df['user_id'].nunique():.1f}")
print(f"  Users with only 1 action: {(df.groupby('user_id').size() == 1).sum():,}")
buy_only = ((bv_counts['buy'] > 0) & (bv_counts['cart'] == 0) & (bv_counts['fav'] == 0))
print(f"  Users with buy but no cart/fav: {buy_only.sum():,}")

print("\nDone.")
