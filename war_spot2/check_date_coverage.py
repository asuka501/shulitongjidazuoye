import pandas as pd
import pyreadr

# 读取数据
result = pyreadr.read_r('oryx_data.rds')
df = result[None]

# 确保 event_date 为日期类型
df['event_date'] = pd.to_datetime(df['event_date'])

# 过滤有效日期
df = df[df['event_date'].notna()]

# 提取年月
df['year_month'] = df['event_date'].dt.to_period('M')

# 按年月分组，计算该组的最小日期和最大日期
monthly_range = df.groupby('year_month')['event_date'].agg(['min', 'max']).reset_index()

# 添加期望的完整月份首尾日期
def expected_range(ym):
    first_day = pd.Timestamp(year=ym.year, month=ym.month, day=1)
    last_day = first_day + pd.offsets.MonthEnd(0)
    return pd.Series([first_day, last_day])

expected = monthly_range['year_month'].apply(expected_range)
monthly_range['expected_min'] = expected.apply(lambda x: x[0])
monthly_range['expected_max'] = expected.apply(lambda x: x[1])

# 判断是否覆盖完整
monthly_range['min_match'] = monthly_range['min'] == monthly_range['expected_min']
monthly_range['max_match'] = monthly_range['max'] == monthly_range['expected_max']
monthly_range['is_complete'] = monthly_range['min_match'] & monthly_range['max_match']

# 打印所有月份的信息
print("各月份日期覆盖情况（实际最小/最大 vs 完整月份首尾）：\n")
for _, row in monthly_range.iterrows():
    ym = row['year_month']
    print(f"{ym}:")
    print(f"  实际日期范围: {row['min'].date()} 至 {row['max'].date()}")
    print(f"  期望完整范围: {row['expected_min'].date()} 至 {row['expected_max'].date()}")
    print(f"  是否覆盖整月: {'是' if row['is_complete'] else '否'}")
    if not row['min_match']:
        print(f"    ⚠️ 月初数据缺失（缺少 {row['expected_min'].date()} 至 {(row['min'] - pd.Timedelta(days=1)).date()}）")
    if not row['max_match']:
        print(f"    ⚠️ 月末数据缺失（缺少 {(row['max'] + pd.Timedelta(days=1)).date()} 至 {row['expected_max'].date()}）")
    print()

# 重点关注首尾月份
print("=" * 60)
print("重点关注：2022年1月和2026年1月")
for ym in ['2022-01', '2026-01']:
    row = monthly_range[monthly_range['year_month'].astype(str) == ym]
    if not row.empty:
        row = row.iloc[0]
        print(f"\n{ym}:")
        print(f"  实际日期范围: {row['min'].date()} 至 {row['max'].date()}")
        print(f"  期望完整范围: {row['expected_min'].date()} 至 {row['expected_max'].date()}")
        if row['min_match'] and row['max_match']:
            print("  ✅ 数据覆盖整月，无缺失。")
        else:
            if not row['min_match']:
                print(f"  ❌ 缺少月初数据：{row['expected_min'].date()} 至 {(row['min'] - pd.Timedelta(days=1)).date()}")
            if not row['max_match']:
                print(f"  ❌ 缺少月末数据：{(row['max'] + pd.Timedelta(days=1)).date()} 至 {row['expected_max'].date()}")
    else:
        print(f"\n{ym}: 没有数据！")