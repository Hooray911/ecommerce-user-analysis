# -*- coding: utf-8 -*-
"""EDA — UserBehavior 数据集"""
import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')

path = r"D:\vibecoding_workspace\Claude_Code\淘宝用户行为分析\UserBehavior_clean.csv"
cols = ['user_id', 'item_id', 'category_id', 'behavior_type', 'timestamp']

print("加载数据...")
df = pd.read_csv(path, names=cols, header=None)
df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
df['date'] = df['datetime'].dt.strftime('%Y-%m-%d')
df['hour'] = df['datetime'].dt.hour
df['weekday'] = df['datetime'].dt.weekday
df['year_week'] = df['datetime'].dt.strftime('%Y-W%V')

results = {}

# 1. 整体概览
print("1. 整体概览")
total_rows = len(df)
date_min = df['datetime'].min()
date_max = df['datetime'].max()
total_days = (date_max - date_min).days + 1
results['overview'] = {
    'total_records': int(total_rows),
    'unique_users': int(df['user_id'].nunique()),
    'unique_items': int(df['item_id'].nunique()),
    'unique_categories': int(df['category_id'].nunique()),
    'date_range_start': date_min.strftime('%Y-%m-%d'),
    'date_range_end': date_max.strftime('%Y-%m-%d'),
    'total_days': int(total_days)
}
print(f"  总记录:{total_rows:,} 用户:{results['overview']['unique_users']:,} 时间:{date_min.strftime('%Y-%m-%d')}~{date_max.strftime('%Y-%m-%d')}")

bt = df['behavior_type'].value_counts().to_dict()
results['behavior_dist'] = {k: int(v) for k, v in sorted(bt.items(), key=lambda x: x[1], reverse=True)}

# 2. 每日趋势
print("2. 每日趋势")
daily = df.groupby(['date', 'behavior_type']).size().unstack(fill_value=0)
daily_total = daily.sum(axis=1)
results['daily_trend'] = []
for d in sorted(daily.index):
    r = {'date': str(d), 'total': int(daily_total[d]), 'pv':0,'fav':0,'cart':0,'buy':0}
    for b in ['pv','fav','cart','buy']:
        if b in daily.columns:
            r[b] = int(daily.at[d, b])
    results['daily_trend'].append(r)

daily_buy = [d['buy'] for d in results['daily_trend']]
print(f"  日均PV:{np.mean([d['pv'] for d in results['daily_trend']]):,.0f} 日均购买:{np.mean(daily_buy):,.0f}")

# 3. 每周趋势
print("3. 每周趋势")
weekly = df.groupby(['year_week', 'behavior_type']).size().unstack(fill_value=0)
weekly_total = weekly.sum(axis=1)
results['weekly_trend'] = []
for w in sorted(weekly.index):
    r = {'week': str(w), 'total': int(weekly_total[w]), 'pv':0,'fav':0,'cart':0,'buy':0}
    for b in ['pv','fav','cart','buy']:
        if b in weekly.columns:
            r[b] = int(weekly.at[w, b])
    results['weekly_trend'].append(r)

# 4. 每小时分布
print("4. 每小时分布")
hourly = df.groupby(['hour', 'behavior_type']).size().unstack(fill_value=0)
hourly_total = hourly.sum(axis=1)
results['hourly_trend'] = []
for h in range(24):
    r = {'hour': h, 'total': int(hourly_total.get(h, 0)), 'pv':0,'fav':0,'cart':0,'buy':0}
    if h in hourly.index:
        for b in ['pv','fav','cart','buy']:
            if b in hourly.columns:
                r[b] = int(hourly.at[h, b])
    results['hourly_trend'].append(r)

# 5. 星期分布
print("5. 星期分布")
wd = df.groupby(['weekday', 'behavior_type']).size().unstack(fill_value=0)
wd_total = wd.sum(axis=1)
wdn = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
results['weekday_trend'] = []
for d in range(7):
    r = {'weekday': d, 'name': wdn[d], 'total': int(wd_total.get(d, 0)), 'pv':0,'fav':0,'cart':0,'buy':0}
    if d in wd.index:
        for b in ['pv','fav','cart','buy']:
            if b in wd.columns:
                r[b] = int(wd.at[d, b])
    results['weekday_trend'].append(r)

# 6. 用户活跃度
print("6. 用户活跃度")
ua = df.groupby('user_id').size()
ub = df[df['behavior_type']=='buy'].groupby('user_id').size()
bins = [0, 1, 5, 20, 50, 100, 500, float('inf')]
labels = ['1','2-5','6-20','21-50','51-100','101-500','500+']
ua_seg = pd.cut(ua, bins=bins, labels=labels, right=True).value_counts().sort_index()
results['user_activity_dist'] = [{'segment':str(k), 'count':int(v)} for k,v in ua_seg.items()]
results['user_stats'] = {
    'avg_actions': round(float(ua.mean()), 1),
    'median_actions': int(ua.median()),
    'avg_buys': round(float(ub.mean()), 2),
    'max_actions': int(ua.max()),
    'active_users_bought': int(len(ub))
}

# 7. 品类/商品Top
print("7. 品类/商品Top")
cat_buy = df[df['behavior_type']=='buy'].groupby('category_id').size()
cat_pv = df[df['behavior_type']=='pv'].groupby('category_id').size()
top_cats = df.groupby('category_id').size().sort_values(ascending=False).head(20)
results['top_categories'] = []
for cid in top_cats.index:
    pv_c = int(cat_pv.get(cid, 0))
    buy_c = int(cat_buy.get(cid, 0))
    results['top_categories'].append({
        'category_id': int(cid), 'total_actions': int(top_cats[cid]),
        'pv': pv_c, 'buy': buy_c,
        'conversion': round(buy_c/pv_c*100, 2) if pv_c > 0 else 0
    })

item_buy = df[df['behavior_type']=='buy'].groupby('item_id').size()
top_items = df.groupby('item_id').size().sort_values(ascending=False).head(20)
results['top_items'] = []
for iid in top_items.index:
    results['top_items'].append({
        'item_id': int(iid), 'total_actions': int(top_items[iid]),
        'buy': int(item_buy.get(iid, 0))
    })

# 8. 用户行为路径
print("8. 用户行为路径")
ubs = df.groupby('user_id')['behavior_type'].apply(set)
def has(s, key): return key in s
results['behavior_path'] = {
    'pv_only': int((ubs == {'pv'}).sum()),
    'full_funnel': int(ubs.apply(lambda x: all(k in x for k in ['pv','fav','cart','buy'])).sum()),
    'with_buy': int(ubs.apply(lambda x: 'buy' in x).sum()),
    'without_buy': int(ubs.apply(lambda x: 'buy' not in x).sum()),
    'pv_buy_no_cart_fav': int(ubs.apply(lambda x: 'pv' in x and 'buy' in x and 'cart' not in x and 'fav' not in x).sum()),
}

# 9. 购买频次分布
print("9. 购买频次分布")
bf_bins = [1, 2, 3, 5, 10, 20, float('inf')]
bf_labels = ['1次','2次','3-5次','6-10次','11-20次','20次+']
bf_seg = pd.cut(pd.Series(ub.values), bins=bf_bins, labels=bf_labels, right=True).value_counts().sort_index()
results['buy_frequency_dist'] = [{'segment':str(k), 'count':int(v)} for k,v in bf_seg.items()]

# 统计峰值信息
peak_day = max(results['daily_trend'], key=lambda x: x['buy'])
peak_hour = max(results['hourly_trend'], key=lambda x: x['total'])
print(f"  购买峰值日:{peak_day['date']} 高峰小时:{peak_hour['hour']}:00")
results['highlights'] = {
    'peak_buy_date': peak_day['date'],
    'peak_hour': peak_hour['hour'],
    'top_cat_conversion': results['top_categories'][0]['conversion'] if results['top_categories'] else 0
}

with open(r"D:\vibecoding_workspace\Claude_Code\淘宝用户行为分析\eda_results.json", 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\nEDA完成! {len(results)} 组指标 -> eda_results.json")
