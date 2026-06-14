import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from arch.bootstrap import StationaryBootstrap
import pyreadr

# ========== 1. Data Loading ==========
result = pyreadr.read_r('oryx_data.rds')
df = result[None]

# Data preprocessing
df['event_date'] = pd.to_datetime(df['event_date'])
df = df[df['event_date'].notna()].copy()
df['count'] = 1

# Filter date range: 2022-03-01 to 2026-01-31
start_date = pd.to_datetime('2022-03-01')
end_date = pd.to_datetime('2026-01-31')
df = df[(df['event_date'] >= start_date) & (df['event_date'] <= end_date)]

# ========== 2. Load Weights CSV ==========
weight_df = pd.read_csv('装备权重分配.csv', encoding='utf-8')

# Weight column name
weight_col = '权重 (精确到小数点后 6 位)'

# Chinese to English equipment type mapping
chinese_to_english = {
    '海军舰艇和潜艇': 'Naval Ships and Submarines',
    '飞机': 'Aircraft',
    '地对空导弹系统 (一套)': 'Surface-To-Air Missile Systems',
    '直升机': 'Helicopters',
    '自走式高射炮': 'Self-Propelled Anti-Aircraft Guns',
    '雷达': 'Radars',
    '自走式火炮': 'Self-Propelled Artillery',
    '火箭和导弹发射系统': 'Rocket and Missile Artillery',
    '坦克': 'Tanks',
    '指挥所和通信站': 'Command Posts And Communications Stations',
    '自走式反坦克导弹系统': 'Self-Propelled Anti-Tank Missile Systems',
    '步兵战车': 'Infantry Fighting Vehicles',
    '干扰机和欺骗系统': 'Jammers And Deception Systems',
    '装甲战车': 'Armoured Fighting Vehicles',
    '火炮 (迫击炮 / 火箭炮等)': 'Artillery and Missile Support Vehicles And Equipment',
    '无人地面车辆': 'Unmanned Ground Vehicles',
    '牵引火炮': 'Towed Artillery',
    '防地雷反伏击车': 'Mine-Resistant Ambush Protected',
    '工程车辆及装备': 'Engineering Vehicles And Equipment',
    '无人作战飞行器': 'Unmanned Combat Aerial Vehicles',
    '装甲运兵车': 'Armoured Personnel Carriers',
    '步兵机动车': 'Infantry Mobility Vehicles',
    '火炮和导弹支援车辆及装备': 'Artillery and Missile Support Vehicles And Equipment',
    '高射炮': 'Anti-Aircraft Guns',
    '卡车、车辆、吉普车和火车': 'Trucks, Vehicles, Jeeps, and Trains',
    '侦察无人机': 'Reconnaissance Unmanned Aerial Vehicles'
}

# Map weights to English types
weight_dict = {}
for chn, eng in chinese_to_english.items():
    w = weight_df.loc[weight_df['装备类别'] == chn, weight_col].values
    if len(w) > 0:
        weight_dict[eng] = w[0]
    else:
        print(f"Warning: No weight found for Chinese category {chn}")

# Check for missing equipment types in weight dictionary
missing_types = set(df['equipment_type'].unique()) - set(weight_dict.keys())
if missing_types:
    print(f"Warning: The following equipment types have no assigned weights: {missing_types}, using weight 0")
    for mt in missing_types:
        weight_dict[mt] = 0.0

# Add weight column to dataframe
df['weight'] = df['equipment_type'].map(weight_dict)
df['value'] = df['weight']

# ========== 3. Complete Daily Data ==========
# Aggregate daily total value by side
daily_value = df.groupby(['event_date', 'cntry_army'])['value'].sum().reset_index()
daily_value.rename(columns={'cntry_army': 'side'}, inplace=True)

# Generate complete date range
full_dates = pd.date_range(start=start_date, end=end_date)


# Function to complete daily data for a specific side
def complete_daily(dfside, sidename):
    dfside = dfside[dfside['side'] == sidename][['event_date', 'value']].copy()
    dfside = dfside.set_index('event_date').reindex(full_dates, fill_value=0).reset_index()
    dfside.columns = ['event_date', 'value']
    dfside['side'] = sidename
    return dfside


russia_daily = complete_daily(daily_value, 'Russia')
ukraine_daily = complete_daily(daily_value, 'Ukraine')
daily_complete = pd.concat([russia_daily, ukraine_daily])
daily_complete['year_month'] = daily_complete['event_date'].dt.to_period('M')


# ========== 4. Statistical Functions ==========
def two_sample_permutation_test(values1, values2, nperm=1000):
    """Permutation test: Compare mean difference between two samples"""
    if len(values1) == 0 or len(values2) == 0:
        return np.nan
    observed_diff = np.mean(values1) - np.mean(values2)
    combined = np.concatenate([values1, values2])
    n1 = len(values1)
    nperm = min(nperm, 1000)
    diffs = []
    for _ in range(nperm):
        permuted = np.random.permutation(combined)
        diff = np.mean(permuted[:n1]) - np.mean(permuted[n1:])
        diffs.append(diff)
    p_value = (np.sum(np.abs(diffs) >= np.abs(observed_diff)) + 1) / (nperm + 1)
    return p_value


def bootstrap_ci(series, blocksize=7, nbootstrap=500):
    """Block Bootstrap to calculate 95% confidence interval"""
    if len(series) == 0:
        return (np.nan, np.nan)
    n = len(series)
    boottotals = []
    for _ in range(nbootstrap):
        n_blocks = int(np.ceil(n / blocksize))
        start_indices = np.random.randint(0, n - blocksize + 1, size=n_blocks)
        sampled = np.concatenate([series[i:i + blocksize] for i in start_indices])
        sampled = sampled[:n]
        boottotals.append(sampled.sum())
    ci_low = np.percentile(boottotals, 2.5)
    ci_high = np.percentile(boottotals, 97.5)
    return (ci_low, ci_high)


# ========== 5. Monthly Statistical Analysis ==========
months = sorted(daily_complete['year_month'].unique())
results = []

for month in months:
    month_data = daily_complete[daily_complete['year_month'] == month]
    russia_vals = month_data[month_data['side'] == 'Russia']['value'].values
    ukraine_vals = month_data[month_data['side'] == 'Ukraine']['value'].values

    # Monthly total value
    russia_total = russia_vals.sum()
    ukraine_total = ukraine_vals.sum()

    # Confidence intervals
    russia_ci = bootstrap_ci(russia_vals)
    ukraine_ci = bootstrap_ci(ukraine_vals)

    # Permutation test
    p_val = two_sample_permutation_test(russia_vals, ukraine_vals)

    # Significance judgment
    if np.isnan(p_val):
        significance = "Cannot test"
    elif p_val < 0.05:
        significance = "Significant"
    else:
        significance = "Not significant"

    # Determine which side lost more
    if russia_total > ukraine_total:
        more_loss = "Russia"
    elif ukraine_total > russia_total:
        more_loss = "Ukraine"
    else:
        more_loss = "Equal"

    results.append({
        'month': str(month),
        'russia_total': russia_total,
        'ukraine_total': ukraine_total,
        'russia_ci_low': russia_ci[0],
        'russia_ci_high': russia_ci[1],
        'ukraine_ci_low': ukraine_ci[0],
        'ukraine_ci_high': ukraine_ci[1],
        'p_value': p_val,
        'significance': significance,
        'more_loss_side': more_loss
    })

# Save results CSV
results_df = pd.DataFrame(results)
results_df.to_csv('monthly_weighted_summary.csv', index=False)
print("Monthly weighted summary saved as monthly_weighted_summary.csv")

# ========== 6. Plot Original Trend Chart ==========
plt.figure(figsize=(14, 6))
plt.plot(range(len(results_df)), results_df['russia_total'], marker='o', label='Russia', color='#d62728')
plt.plot(range(len(results_df)), results_df['ukraine_total'], marker='s', label='Ukraine', color='#1f77b4')
plt.xticks(range(len(results_df)), results_df['month'], rotation=90)
plt.xlabel('Month')
plt.ylabel('Total Weighted Loss Value (Proportion)')
plt.title('Monthly Weighted Total Loss Value (Russia vs Ukraine)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('monthly_weighted_trend.png', dpi=300)
plt.close('all')
print("Original trend chart saved as monthly_weighted_trend.png")

# ========== 7. Plot Monthly Confidence Intervals Chart ==========
plt.figure(figsize=(16, 8))
x = np.arange(len(results_df))
width = 0.35

# Calculate error bar lengths
russia_err_low = results_df['russia_total'] - results_df['russia_ci_low']
russia_err_high = results_df['russia_ci_high'] - results_df['russia_total']
ukraine_err_low = results_df['ukraine_total'] - results_df['ukraine_ci_low']
ukraine_err_high = results_df['ukraine_ci_high'] - results_df['ukraine_total']

# Plot bar charts with error bars
plt.bar(x - width / 2, results_df['russia_total'], width,
        yerr=[russia_err_low, russia_err_high],
        capsize=5, label='Russia', color='#d62728', alpha=0.7)
plt.bar(x + width / 2, results_df['ukraine_total'], width,
        yerr=[ukraine_err_low, ukraine_err_high],
        capsize=5, label='Ukraine', color='#1f77b4', alpha=0.7)

# Add significance markers
for i, row in results_df.iterrows():
    if row['significance'] == 'Significant':
        max_val = max(row['russia_ci_high'], row['ukraine_ci_high'])
        plt.text(i, max_val * 1.05, '*', ha='center', va='bottom',
                 fontsize=16, color='black', fontweight='bold')

plt.xticks(x, results_df['month'], rotation=90)
plt.xlabel('Month')
plt.ylabel('Total Weighted Loss Value (Proportion)')
plt.title(
    'Monthly Weighted Loss Value with 95% Confidence Intervals\n(* indicates statistically significant difference at p<0.05)')
plt.legend()
plt.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('monthly_confidence_intervals.png', dpi=300)
plt.close('all')
print("Monthly confidence intervals chart saved as monthly_confidence_intervals.png")