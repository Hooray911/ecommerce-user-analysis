# -*- coding: utf-8 -*-
"""Funnel analysis + 8-class RFM segmentation (refined)"""
import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')

path = r"D:\vibecoding_workspace\Claude_Code\淘宝用户行为分析\UserBehavior_clean.csv"
cols = ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']

print("Loading data...")
df = pd.read_csv(path, names=cols, header=None)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
df['date'] = df['datetime'].dt.strftime('%Y-%m-%d')

results = {}

# ============================================================
# 1. Funnel Analysis (same as before)
# ============================================================
print("=" * 60)
print("1. Conversion Funnel Analysis")
print("=" * 60)

total_users = df['user_id'].nunique()
total_records = len(df)
pv_count = int((df['behavior_type']=='pv').sum())
fav_count = int((df['behavior_type']=='fav').sum())
cart_count = int((df['behavior_type']=='cart').sum())
buy_count = int((df['behavior_type']=='buy').sum())
users_pv = int(df[df['behavior_type']=='pv']['user_id'].nunique())
users_fav = int(df[df['behavior_type']=='fav']['user_id'].nunique())
users_cart = int(df[df['behavior_type']=='cart']['user_id'].nunique())
users_buy = int(df[df['behavior_type']=='buy']['user_id'].nunique())

fav_set = set(df[df['behavior_type']=='fav']['user_id'].unique())
cart_set = set(df[df['behavior_type']=='cart']['user_id'].unique())
buy_set = set(df[df['behavior_type']=='buy']['user_id'].unique())
fav_buy_overlap = len(fav_set & buy_set)
cart_buy_overlap = len(cart_set & buy_set)

fav_to_buy_user = fav_buy_overlap / users_fav * 100 if users_fav > 0 else 0
cart_to_buy_user = cart_buy_overlap / users_cart * 100 if users_cart > 0 else 0
pv_to_buy_user = users_buy / users_pv * 100
pv_to_buy_action = buy_count / pv_count * 100
fav_to_buy_action = buy_count / fav_count * 100 if fav_count > 0 else 0
cart_to_buy_action = buy_count / cart_count * 100 if cart_count > 0 else 0

print(f"  Records: {total_records:,}, Users: {total_users:,}")
print(f"  pv: {pv_count:,} ({users_pv:,} users)")
print(f"  fav: {fav_count:,} ({users_fav:,} users)")
print(f"  cart: {cart_count:,} ({users_cart:,} users)")
print(f"  buy: {buy_count:,} ({users_buy:,} users)")

results['funnel_users'] = [
    {'stage': 'Browse(pv)', 'users': users_pv, 'pct': 100.0},
    {'stage': 'Favorite(fav)', 'users': users_fav, 'pct': round(users_fav/total_users*100, 2)},
    {'stage': 'Cart(cart)', 'users': users_cart, 'pct': round(users_cart/total_users*100, 2)},
    {'stage': 'Purchase(buy)', 'users': users_buy, 'pct': round(users_buy/total_users*100, 2)},
]
results['funnel_actions'] = [
    {'stage': 'Browse(pv)', 'actions': pv_count, 'pct': 100.0},
    {'stage': 'Favorite(fav)', 'actions': fav_count, 'pct': round(fav_count/pv_count*100, 2)},
    {'stage': 'Cart(cart)', 'actions': cart_count, 'pct': round(cart_count/pv_count*100, 2)},
    {'stage': 'Purchase(buy)', 'actions': buy_count, 'pct': round(buy_count/pv_count*100, 2)},
]
results['funnel_insight'] = {
    'pv_to_buy_action_rate': round(pv_to_buy_action, 2),
    'fav_to_buy_user_rate': round(fav_to_buy_user, 2),
    'cart_to_buy_user_rate': round(cart_to_buy_user, 2),
    'pv_to_buy_user_rate': round(pv_to_buy_user, 2),
    'total_users': total_users,
    'buy_users': users_buy,
    'fav_users_who_buy': fav_buy_overlap,
    'cart_users_who_buy': cart_buy_overlap,
    'dropoff_pv_to_fav': round((1 - users_fav/users_pv) * 100, 2),
    'dropoff_pv_to_cart': round((1 - users_cart/users_pv) * 100, 2),
    'dropoff_pv_to_buy': round((1 - users_buy/users_pv) * 100, 2),
}

# ============================================================
# 2. Weight Calculation
# ============================================================
print("\n" + "=" * 60)
print("2. Weight Calculation")
print("=" * 60)

suggested = {'pv': 1, 'fav': 2, 'cart': 3, 'buy': 10}
print(f"  Final weights: {suggested}")
results['weights'] = {
    'final': suggested,
    'method': 'suggested',
    'note': 'Using user-suggested weights (buy=10, cart=3, fav=2, pv=1)'
}

# ============================================================
# 3. RFM Model — 8-Class Segmentation
# ============================================================
print("\n" + "=" * 60)
print("3. RFM Model (8-Class)")
print("=" * 60)

ref_date = df['datetime'].max()
print(f"  Reference date: {ref_date}")

user_agg = df.groupby('user_id').agg(
    last_action_date=('date', 'max'),
    first_action_date=('date', 'min'),
    total_pv=('behavior_type', lambda x: int((x=='pv').sum())),
    total_fav=('behavior_type', lambda x: int((x=='fav').sum())),
    total_cart=('behavior_type', lambda x: int((x=='cart').sum())),
    total_buy=('behavior_type', lambda x: int((x=='buy').sum())),
    total_actions=('behavior_type', 'count'),
    unique_dates=('date', 'nunique'),
    unique_items=('item_id', 'nunique'),
    unique_cats=('category_id', 'nunique'),
).reset_index()

w = suggested
user_agg['value_score'] = (
    user_agg['total_pv'] * w['pv'] +
    user_agg['total_fav'] * w['fav'] +
    user_agg['total_cart'] * w['cart'] +
    user_agg['total_buy'] * w['buy']
)

user_agg['recency_days'] = (ref_date - pd.to_datetime(user_agg['last_action_date'])).dt.days
user_agg['active_days'] = (pd.to_datetime(user_agg['last_action_date']) - pd.to_datetime(user_agg['first_action_date'])).dt.days

print(f"  Value score: {user_agg['value_score'].min():.0f} ~ {user_agg['value_score'].max():.0f}")
print(f"  Mean value: {user_agg['value_score'].mean():.1f}, Median: {user_agg['value_score'].median():.0f}")

# Assign scores using rank-based quintiles
n_users = len(user_agg)
user_agg['R_rank'] = user_agg['recency_days'].rank(ascending=False, method='first')
user_agg['F_rank'] = user_agg['total_actions'].rank(ascending=True, method='first')
user_agg['M_rank'] = user_agg['value_score'].rank(ascending=True, method='first')

user_agg['R_score'] = pd.cut(user_agg['R_rank'], bins=5, labels=[5, 4, 3, 2, 1]).astype(int)
user_agg['F_score'] = pd.cut(user_agg['F_rank'], bins=5, labels=[1, 2, 3, 4, 5]).astype(int)
user_agg['M_score'] = pd.cut(user_agg['M_rank'], bins=5, labels=[1, 2, 3, 4, 5]).astype(int)

# Binary labels: high vs low (median split, >= 3 = high)
user_agg['R_high'] = (user_agg['R_score'] >= 3).astype(int)
user_agg['F_high'] = (user_agg['F_score'] >= 3).astype(int)
user_agg['M_high'] = (user_agg['M_score'] >= 3).astype(int)

print(f"  R high (>=3): {(user_agg['R_high']==1).sum():,}")
print(f"  F high (>=3): {(user_agg['F_high']==1).sum():,}")
print(f"  M high (>=3): {(user_agg['M_high']==1).sum():,}")

# Quantile thresholds
results['rfm_thresholds'] = {}
for name, col in [('recency_days', 'recency_days'), ('frequency', 'total_actions'), ('value_score', 'value_score')]:
    qs = user_agg[col].quantile([0.2, 0.4, 0.6, 0.8])
    results['rfm_thresholds'][name] = {
        'P20': round(float(qs.iloc[0]), 1),
        'P40': round(float(qs.iloc[1]), 1),
        'P60': round(float(qs.iloc[2]), 1),
        'P80': round(float(qs.iloc[3]), 1),
    }
    print(f"  {name}: P20={qs.iloc[0]:.1f}, P40={qs.iloc[1]:.1f}, P60={qs.iloc[2]:.1f}, P80={qs.iloc[3]:.1f}")

# ============================================================
# 4. 8-Class Segmentation
# ============================================================
print("\n" + "=" * 60)
print("4. 8-Class User Segmentation")
print("=" * 60)

def classify_8(row):
    """
    Standard RFM 8-class segmentation using median split (score >= 3 = high):

    R high = recently active (good)
    R low  = long time since last action (bad)
    F high = frequent actions (good)
    F low  = few actions (bad)
    M high = high value score (good)
    M low  = low value score (bad)
    """
    r_hi = int(row['R_high'])   # 1=high(recent), 0=low(distant)
    f_hi = int(row['F_high'])   # 1=high(frequent), 0=low(infrequent)
    m_hi = int(row['M_high'])   # 1=high(value), 0=low(value)

    if r_hi and f_hi and m_hi:
        return '重要价值用户'
    elif r_hi and not f_hi and m_hi:
        return '重要发展用户'
    elif not r_hi and f_hi and m_hi:
        return '重要保持用户'
    elif not r_hi and not f_hi and m_hi:
        return '重要挽留用户'
    elif r_hi and f_hi and not m_hi:
        return '一般价值用户'
    elif r_hi and not f_hi and not m_hi:
        return '一般发展用户'
    elif not r_hi and f_hi and not m_hi:
        return '一般保持用户'
    else:
        return '一般挽留用户'

# English mapping for reference
en_names = {
    '重要价值用户': 'Champions',
    '重要发展用户': 'Potential Loyalists',
    '重要保持用户': 'At Risk — Need Attention',
    '重要挽留用户': 'Cannot Lose — High Value Dormant',
    '一般价值用户': 'Recent Users — Low Value',
    '一般发展用户': 'New / Potential',
    '一般保持用户': 'Hibernating',
    '一般挽留用户': 'Lost / Dormant',
}

# Strategy mapping per segment
strategies = {
    '重要价值用户': 'VIP权益维护，优先服务，新品首发邀请',
    '重要发展用户': '提升活跃频次，推荐高关联品类，引导收藏加购',
    '重要保持用户': '紧急召回：限时优惠券、大促预告、短信Push触达',
    '重要挽留用户': '最高优先级挽回：大额折扣、会员权益赠送、人工关怀',
    '一般价值用户': '提升客单价：关联推荐、加购引导、凑单满减',
    '一般发展用户': '新用户引导：首单立减、新手任务、品类偏好探索',
    '一般保持用户': '低成本唤醒：签到活动、品类促销Push、周末专题',
    '一般挽留用户': '低优先级：批量EDM、平台级大促触达',
}

user_agg['segment'] = user_agg.apply(classify_8, axis=1)

# Ordered segments for report
seg_order = ['重要价值用户', '重要发展用户', '重要保持用户', '重要挽留用户',
             '一般价值用户', '一般发展用户', '一般保持用户', '一般挽留用户']

seg_dist = user_agg['segment'].value_counts()
results['segments'] = []

for seg_name in seg_order:
    if seg_name not in seg_dist.index:
        continue
    seg = user_agg[user_agg['segment'] == seg_name]
    seg_buy_users = int((seg['total_buy'] > 0).sum())
    seg_has_cart = int((seg['total_cart'] > 0).sum())
    seg_has_fav = int((seg['total_fav'] > 0).sum())

    results['segments'].append({
        'name': seg_name,
        'name_en': en_names.get(seg_name, ''),
        'user_count': int(len(seg)),
        'pct': round(len(seg) / n_users * 100, 2),
        'avg_recency': round(float(seg['recency_days'].mean()), 1),
        'avg_actions': round(float(seg['total_actions'].mean()), 1),
        'avg_value': round(float(seg['value_score'].mean()), 1),
        'avg_buy': round(float(seg['total_buy'].mean()), 2),
        'total_buy': int(seg['total_buy'].sum()),
        'buy_rate': round(seg_buy_users / len(seg) * 100, 2),
        'avg_r_score': round(float(seg['R_score'].mean()), 1),
        'avg_f_score': round(float(seg['F_score'].mean()), 1),
        'avg_m_score': round(float(seg['M_score'].mean()), 1),
        'avg_active_days': round(float(seg['active_days'].mean()), 1),
        'avg_unique_items': round(float(seg['unique_items'].mean()), 1),
        'avg_unique_cats': round(float(seg['unique_cats'].mean()), 1),
        'cart_rate': round(seg_has_cart / len(seg) * 100, 2),
        'fav_rate': round(seg_has_fav / len(seg) * 100, 2),
        'strategy': strategies.get(seg_name, ''),
    })
    print(f"  {seg_name} ({en_names.get(seg_name, '')}): {len(seg):,}人 "
          f"({len(seg)/n_users*100:.1f}%) "
          f"Val={seg['value_score'].mean():.0f} "
          f"Buy={(seg['total_buy']>0).sum()/len(seg)*100:.0f}%")

# ============================================================
# 5. RFM Matrix (R × F cross-tab with user count and avg M)
# ============================================================
print("\n5. RFM Cross Matrix")
rfm_matrix = user_agg.groupby(['R_score', 'F_score']).agg(
    user_count=('user_id', 'count'),
    avg_value=('value_score', 'mean'),
    avg_buy=('total_buy', 'mean'),
    total_buy=('total_buy', 'sum'),
).reset_index()
results['rfm_matrix'] = []
for _, row in rfm_matrix.iterrows():
    results['rfm_matrix'].append({
        'r': int(row['R_score']),
        'f': int(row['F_score']),
        'count': int(row['user_count']),
        'avg_value': round(float(row['avg_value']), 1),
        'avg_buy': round(float(row['avg_buy']), 2),
        'total_buy': int(row['total_buy']),
    })

# M × F cross-tab
mf_matrix = user_agg.groupby(['M_score', 'F_score']).size().reset_index(name='count')
results['mf_matrix'] = []
for _, row in mf_matrix.iterrows():
    results['mf_matrix'].append({
        'm': int(row['M_score']),
        'f': int(row['F_score']),
        'count': int(row['count']),
    })

# RFM distribution
results['rfm_distribution'] = {
    'r_dist': {int(k): int(v) for k, v in user_agg['R_score'].value_counts().sort_index().items()},
    'f_dist': {int(k): int(v) for k, v in user_agg['F_score'].value_counts().sort_index().items()},
    'm_dist': {int(k): int(v) for k, v in user_agg['M_score'].value_counts().sort_index().items()},
}

# RFM summary
results['rfm_summary'] = {
    'total_users': n_users,
    'avg_recency_days': round(float(user_agg['recency_days'].mean()), 1),
    'avg_frequency': round(float(user_agg['total_actions'].mean()), 1),
    'avg_value_score': round(float(user_agg['value_score'].mean()), 1),
    'median_recency': round(float(user_agg['recency_days'].median()), 1),
    'median_frequency': round(float(user_agg['total_actions'].median()), 0),
    'median_value': round(float(user_agg['value_score'].median()), 0),
    'avg_buy_per_user': round(float(user_agg['total_buy'].mean()), 2),
    'avg_items_per_user': round(float(user_agg['unique_items'].mean()), 1),
    'avg_cats_per_user': round(float(user_agg['unique_cats'].mean()), 1),
}

# Segment summary rollups
results['segment_summary'] = {
    'high_value_total': int(len(user_agg[user_agg['M_high'] == 1])),
    'high_value_pct': round(len(user_agg[user_agg['M_high'] == 1]) / n_users * 100, 2),
    'recent_total': int(len(user_agg[user_agg['R_high'] == 1])),
    'recent_pct': round(len(user_agg[user_agg['R_high'] == 1]) / n_users * 100, 2),
    'frequent_total': int(len(user_agg[user_agg['F_high'] == 1])),
    'frequent_pct': round(len(user_agg[user_agg['F_high'] == 1]) / n_users * 100, 2),
    'champions_pct': round(len(user_agg[user_agg['segment'] == '重要价值用户']) / n_users * 100, 2),
    'at_risk_pct': round(len(user_agg[user_agg['segment'].isin(['重要保持用户', '重要挽留用户'])]) / n_users * 100, 2),
}

# Value contribution by segment
total_buy_all = int(user_agg['total_buy'].sum())
for seg in results['segments']:
    seg['buy_contribution_pct'] = round(seg['total_buy'] / total_buy_all * 100, 2) if total_buy_all > 0 else 0

# Action-level conversion rates
results['action_conversion_rates'] = {
    'pv': round(pv_to_buy_action, 2),
    'fav': round(fav_to_buy_action, 2),
    'cart': round(cart_to_buy_action, 2),
}

# Daily conversion
daily_conv = df.groupby('date').apply(
    lambda x: (x['behavior_type']=='buy').sum() / (x['behavior_type']=='pv').sum() * 100
).reset_index(name='conversion_rate')
results['daily_conversion'] = [
    {'date': str(row['date']), 'rate': round(float(row['conversion_rate']), 3)}
    for _, row in daily_conv.iterrows()
]

print("\nSaving results...")
with open(r"D:\vibecoding_workspace\Claude_Code\淘宝用户行为分析\funnel_rfm_results.json", 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("Done! -> funnel_rfm_results.json")
