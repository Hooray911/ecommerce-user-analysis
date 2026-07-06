# -*- coding: utf-8 -*-
"""数据清洗脚本 — UserBehavior 数据集"""
import pandas as pd
import numpy as np
from datetime import datetime

path = r"D:\vibecoding_workspace\Claude_Code\淘宝用户行为分析\UserBehavior.csv"
outpath = r"D:\vibecoding_workspace\Claude_Code\淘宝用户行为分析\UserBehavior_clean.csv"
cols = ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']

print("=" * 60)
print("加载原始数据...")
print("=" * 60)
df = pd.read_csv(path, names=cols, header=None)
print(f"原始行数: {len(df):,}")

# ---- Step 1: 删除时间戳异常的行 ----
print("\n" + "=" * 60)
print("Step 1: 处理时间戳异常")
print("=" * 60)

# 查看正常时间戳分布 (排除明显异常值)
ts = df['timestamp']
ts_positive = ts[ts > 0]
ts_low = ts_positive.quantile(0.01)
ts_high = ts_positive.quantile(0.99)
print(f"  1%~99%分位数: {ts_low:.0f} ~ {ts_high:.0f}")

# 获取正常时间戳范围，扩大边际
ts_p1 = int(ts_low)
ts_p99 = int(ts_high)
ts_range = ts_p99 - ts_p1

# 设定合理范围：1%分位往前推20%窗口，99%分位往后推20%窗口
ts_lower = ts_p1 - int(ts_range * 0.5)
ts_upper = ts_p99 + int(ts_range * 0.5)

print(f"  合理时间戳范围: {ts_lower} ~ {ts_upper}")
try:
    print(f"  即: {datetime.utcfromtimestamp(ts_lower)} ~ {datetime.utcfromtimestamp(ts_upper)}")
except:
    pass

abnormal_ts_mask = (df['timestamp'] < ts_lower) | (df['timestamp'] > ts_upper)
abnormal_count = abnormal_ts_mask.sum()
print(f"  时间戳异常行数: {abnormal_count:,}")

# 详细展示异常行
if abnormal_count > 0:
    abnormal_rows = df[abnormal_ts_mask]
    print(f"  异常timestamp详情:")
    for _, row in abnormal_rows.iterrows():
        ts_val = row['timestamp']
        try:
            ts_str = datetime.utcfromtimestamp(ts_val).strftime('%Y-%m-%d %H:%M:%S')
        except:
            ts_str = "无法转换"
        print(f"    ts={ts_val} ({ts_str}), user={row['user_id']}, behavior={row['behavior_type']}")

df = df[~abnormal_ts_mask].copy()
print(f"  删除后剩余: {len(df):,}")

# ---- Step 2: 删除完全重复行 ----
print("\n" + "=" * 60)
print("Step 2: 删除完全重复行")
print("=" * 60)
dup_before = len(df)
df.drop_duplicates(inplace=True)
dup_removed = dup_before - len(df)
print(f"  完全重复行: {dup_removed:,}")
print(f"  删除后剩余: {len(df):,}")

# ---- Step 3: 删除同一用户同一秒内对同一商品同一行为的重复 ----
print("\n" + "=" * 60)
print("Step 3: 删除系统记录重复 (同用户+同秒+同商品+同行为)")
print("=" * 60)
dup_system_before = len(df)
df.drop_duplicates(subset=['user_id', 'timestamp', 'item_id', 'behavior_type'], inplace=True)
dup_system = dup_system_before - len(df)
print(f"  系统记录重复: {dup_system:,}")
print(f"  删除后剩余: {len(df):,}")

# 同一用户同一秒对不同商品的操作是合理的，保留
same_ts_diff_item = df.duplicated(subset=['user_id', 'timestamp'], keep=False).sum()
print(f"  仍存在的同用户同秒记录(不同商品/行为): {same_ts_diff_item:,} (合理，保留)")

# ---- Step 4: 保留 behavior_type 为 NULL/空的行 (本数据集中不存在) ----
print("\n" + "=" * 60)
print("Step 4: 最终验证")
print("=" * 60)
print(f"  最终行数: {len(df):,}")
print(f"  行为分布:")
bt = df['behavior_type'].value_counts()
for k, v in bt.items():
    print(f"    {k}: {v:,} ({v/len(df)*100:.2f}%)")

print(f"  时间范围:")
ts_min = df['timestamp'].min()
ts_max = df['timestamp'].max()
print(f"    {datetime.utcfromtimestamp(ts_min)} ~ {datetime.utcfromtimestamp(ts_max)}")
print(f"  唯一用户: {df['user_id'].nunique():,}")
print(f"  唯一商品: {df['item_id'].nunique():,}")
print(f"  唯一类目: {df['category_id'].nunique():,}")

# ---- Step 5: 保存清洗后数据 ----
print("\n" + "=" * 60)
print("Step 5: 保存清洗后数据")
print("=" * 60)
df.to_csv(outpath, index=False, header=False)
print(f"  已保存至: {outpath}")

import os
size_mb = os.path.getsize(outpath) / 1024**2
print(f"  文件大小: {size_mb:.1f} MB")

# ---- 清洗汇总 ----
print("\n" + "=" * 60)
print("清洗汇总")
print("=" * 60)
original = 10218644
final = len(df)
total_removed = original - final
print(f"  原始行数:    {original:>12,}")
print(f"  删除行数:    {total_removed:>12,}  ({total_removed/original*100:.4f}%)")
print(f"  ─────────────────────────────")
print(f"  最终行数:    {final:>12,}")
print(f"  保留比例:    {final/original*100:.2f}%")

print("\nDone.")
