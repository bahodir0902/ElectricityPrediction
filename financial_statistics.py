import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.dates import DateFormatter
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Load and prepare data
df = pd.read_csv('data/payments/confirmed_payment.csv')

df['payment_date'] = pd.to_datetime(df['payment_date'])
df['year_week'] = df['payment_date'].dt.to_period('W')
df['year_month'] = df['payment_date'].dt.to_period('M')
df['year'] = df['payment_date'].dt.to_period('Y')

# Calculate all financial statistics
total_payments_all_time = df['amount'].sum()
total_payments_per_consumer = df.groupby('consumer_id')['amount'].sum()
total_payments_per_day = df.groupby('payment_date')['amount'].sum()
total_payments_per_week = df.groupby('year_week')['amount'].sum()
total_payments_per_month = df.groupby('year_month')['amount'].sum()
total_payments_per_year = df.groupby('year')['amount'].sum()

average_payment_per_consumer = df.groupby('consumer_id')['amount'].mean()
average_payment_per_day = df.groupby('payment_date')['amount'].mean()
average_payment_per_week = df.groupby('year_week')['amount'].mean()
average_payment_per_month = df.groupby('year_month')['amount'].mean()
average_payment_per_year = df.groupby('year')['amount'].mean()

average_payment_per_consumer_per_week = df.groupby(['consumer_id', 'year_week'])['amount'].mean()
average_payment_per_consumer_per_month = df.groupby(['consumer_id', 'year_month'])['amount'].mean()
average_payment_per_consumer_per_year = df.groupby(['consumer_id', 'year'])['amount'].mean()

total_payments_count = df.count()
total_payments_count_day = df.groupby(['payment_date'])['amount'].count()
total_payments_count_week = df.groupby(['year_week'])['amount'].count()
total_payments_count_month = df.groupby(['year_month'])['amount'].count()
total_payments_count_year = df.groupby(['year'])['amount'].count()

# Additional calculations for insights
top_10_consumers_by_amount = total_payments_per_consumer.sort_values(ascending=False).head(10)
bottom_10_consumers_by_amount = total_payments_per_consumer.sort_values(ascending=True).head(10)
top_10_days_by_amount = total_payments_per_day.sort_values(ascending=False).head(10)
top_10_weeks_by_amount = total_payments_per_week.sort_values(ascending=False).head(10)
top_10_months_by_amount = total_payments_per_month.sort_values(ascending=False).head(10)

# Payment frequency analysis
payment_frequency_per_consumer = df.groupby('consumer_id')['payment_date'].count()
top_10_frequent_payers = payment_frequency_per_consumer.sort_values(ascending=False).head(10)
bottom_10_frequent_payers = payment_frequency_per_consumer.sort_values(ascending=True).head(10)

# Calculate average days between payments per user
def calculate_days_between_payments(group):
    if len(group) < 2:
        return np.nan
    dates = group.sort_values()
    differences = dates.diff().dropna()
    return differences.dt.days.mean()

average_days_between_payments = df.groupby('consumer_id')['payment_date'].apply(calculate_days_between_payments)
average_days_between_payments = average_days_between_payments.dropna()

# Monthly payment changes
monthly_payment_changes = total_payments_per_month.pct_change()
monthly_rolling_avg = total_payments_per_month.rolling(3).mean()

# ==================== PLOTTING SECTION ====================

# # 1. Total Payments Overview
# fig, ax = plt.subplots(figsize=(8, 6))
# ax.bar(['Total Payments'], [total_payments_all_time], color='darkgreen', alpha=0.8)
# ax.set_title('Total Payments All Time', fontsize=16, fontweight='bold')
# ax.set_ylabel('Total Amount (UZS)')
# ax.ticklabel_format(style='plain', axis='y')
# # Add value label on bar
# ax.text(0, total_payments_all_time/2, f'UZS {total_payments_all_time:,.0f}',
#         ha='center', va='center', fontsize=12, fontweight='bold', color='white')
# plt.tight_layout()
# plt.show()
#
# # 2. Monthly Payment Totals
# fig, ax = plt.subplots(figsize=(14, 6))
# total_payments_per_month.plot(kind='line', ax=ax, marker='o', linewidth=2, markersize=6, color='darkgreen')
# ax.set_title('Monthly Payment Totals', fontsize=16, fontweight='bold')
# ax.set_xlabel('Month')
# ax.set_ylabel('Total Amount ($)')
# ax.grid(True, alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 3. Weekly Payment Totals
# fig, ax = plt.subplots(figsize=(16, 6))
# total_payments_per_week.plot(kind='line', ax=ax, marker='o', linewidth=1.5, markersize=4, color='navy')
# ax.set_title('Weekly Payment Totals', fontsize=16, fontweight='bold')
# ax.set_xlabel('Week')
# ax.set_ylabel('Total Amount ($)')
# ax.grid(True, alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 4. Daily Payment Totals
# fig, ax = plt.subplots(figsize=(16, 6))
# total_payments_per_day.plot(kind='line', ax=ax, linewidth=1, alpha=0.7, color='purple')
# ax.set_title('Daily Payment Totals', fontsize=16, fontweight='bold')
# ax.set_xlabel('Date')
# ax.set_ylabel('Total Amount ($)')
# ax.grid(True, alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 5. Yearly Payment Totals
# fig, ax = plt.subplots(figsize=(10, 6))
# total_payments_per_year.plot(kind='bar', ax=ax, color='darkred', alpha=0.8)
# ax.set_title('Yearly Payment Totals', fontsize=16, fontweight='bold')
# ax.set_xlabel('Year')
# ax.set_ylabel('Total Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 6. Average Payment per Consumer
# fig, ax = plt.subplots(figsize=(10, 6))
# ax.hist(average_payment_per_consumer, bins=50, alpha=0.7, color='lightblue', edgecolor='black')
# ax.set_title('Distribution of Average Payment per Consumer', fontsize=16, fontweight='bold')
# ax.set_xlabel('Average Payment Amount ($)')
# ax.set_ylabel('Number of Consumers')
# ax.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()
#
# # 7. Average Daily Payments
# fig, ax = plt.subplots(figsize=(14, 6))
# average_payment_per_day.plot(kind='line', ax=ax, linewidth=1.5, color='orange', alpha=0.8)
# ax.set_title('Average Daily Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Date')
# ax.set_ylabel('Average Amount ($)')
# ax.grid(True, alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 8. Average Weekly Payments
# fig, ax = plt.subplots(figsize=(14, 6))
# average_payment_per_week.plot(kind='line', ax=ax, marker='s', linewidth=2, markersize=4, color='teal')
# ax.set_title('Average Weekly Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Week')
# ax.set_ylabel('Average Amount ($)')
# ax.grid(True, alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 9. Average Monthly Payments
# fig, ax = plt.subplots(figsize=(12, 6))
# average_payment_per_month.plot(kind='bar', ax=ax, color='coral', alpha=0.8)
# ax.set_title('Average Monthly Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Month')
# ax.set_ylabel('Average Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 10. Average Yearly Payments
# fig, ax = plt.subplots(figsize=(10, 6))
# average_payment_per_year.plot(kind='bar', ax=ax, color='gold', alpha=0.8)
# ax.set_title('Average Yearly Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Year')
# ax.set_ylabel('Average Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 11. Payment Count by Day
# fig, ax = plt.subplots(figsize=(14, 6))
# total_payments_count_day.plot(kind='line', ax=ax, linewidth=1, color='darkblue', alpha=0.7)
# ax.set_title('Number of Payments per Day', fontsize=16, fontweight='bold')
# ax.set_xlabel('Date')
# ax.set_ylabel('Number of Payments')
# ax.grid(True, alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 12. Payment Count by Week
# fig, ax = plt.subplots(figsize=(14, 6))
# total_payments_count_week.plot(kind='bar', ax=ax, color='mediumseagreen', alpha=0.7)
# ax.set_title('Number of Payments per Week', fontsize=16, fontweight='bold')
# ax.set_xlabel('Week')
# ax.set_ylabel('Number of Payments')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 13. Payment Count by Month
# fig, ax = plt.subplots(figsize=(12, 6))
# total_payments_count_month.plot(kind='bar', ax=ax, color='indianred', alpha=0.8)
# ax.set_title('Number of Payments per Month', fontsize=16, fontweight='bold')
# ax.set_xlabel('Month')
# ax.set_ylabel('Number of Payments')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 14. Payment Count by Year
# fig, ax = plt.subplots(figsize=(10, 6))
# total_payments_count_year.plot(kind='bar', ax=ax, color='darkslategray', alpha=0.8)
# ax.set_title('Number of Payments per Year', fontsize=16, fontweight='bold')
# ax.set_xlabel('Year')
# ax.set_ylabel('Number of Payments')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 15. Top 10 Consumers by Total Amount
# fig, ax = plt.subplots(figsize=(12, 8))
# top_10_consumers_by_amount.plot(kind='bar', ax=ax, color='darkgreen')
# ax.set_title('Top 10 Consumers by Total Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Consumer ID')
# ax.set_ylabel('Total Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 16. Bottom 10 Consumers by Total Amount
# fig, ax = plt.subplots(figsize=(12, 8))
# bottom_10_consumers_by_amount.plot(kind='bar', ax=ax, color='lightcoral')
# ax.set_title('Bottom 10 Consumers by Total Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Consumer ID')
# ax.set_ylabel('Total Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 17. Top 10 Days by Payment Amount
# fig, ax = plt.subplots(figsize=(12, 8))
# top_10_days_by_amount.plot(kind='bar', ax=ax, color='gold')
# ax.set_title('Top 10 Days by Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Date')
# ax.set_ylabel('Total Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 18. Top 10 Weeks by Payment Amount
# fig, ax = plt.subplots(figsize=(12, 8))
# top_10_weeks_by_amount.plot(kind='bar', ax=ax, color='steelblue')
# ax.set_title('Top 10 Weeks by Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Week')
# ax.set_ylabel('Total Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 19. Top 10 Months by Payment Amount
# fig, ax = plt.subplots(figsize=(12, 8))
# top_10_months_by_amount.plot(kind='bar', ax=ax, color='darkseagreen')
# ax.set_title('Top 10 Months by Payment Amount', fontsize=16, fontweight='bold')
# ax.set_xlabel('Month')
# ax.set_ylabel('Total Amount ($)')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 20. Top 10 Most Frequent Payers
# fig, ax = plt.subplots(figsize=(12, 8))
# top_10_frequent_payers.plot(kind='bar', ax=ax, color='purple')
# ax.set_title('Top 10 Most Frequent Payers (Number of Payments)', fontsize=16, fontweight='bold')
# ax.set_xlabel('Consumer ID')
# ax.set_ylabel('Number of Payments')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 21. Bottom 10 Least Frequent Payers
# fig, ax = plt.subplots(figsize=(12, 8))
# bottom_10_frequent_payers.plot(kind='bar', ax=ax, color='lightblue')
# ax.set_title('Bottom 10 Least Frequent Payers (Number of Payments)', fontsize=16, fontweight='bold')
# ax.set_xlabel('Consumer ID')
# ax.set_ylabel('Number of Payments')
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 22. Monthly Payment Changes (Percentage)
# fig, ax = plt.subplots(figsize=(12, 6))
# monthly_payment_changes.plot(kind='bar', ax=ax, color='green', alpha=0.7)
# ax.set_title('Monthly Payment Changes (%)', fontsize=16, fontweight='bold')
# ax.set_xlabel('Month')
# ax.set_ylabel('Percentage Change')
# ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 23. 3-Month Rolling Average of Monthly Payments
# fig, ax = plt.subplots(figsize=(12, 6))
# monthly_rolling_avg.plot(kind='line', ax=ax, marker='o', linewidth=2, color='purple')
# ax.set_title('3-Month Rolling Average of Monthly Payments', fontsize=16, fontweight='bold')
# ax.set_xlabel('Month')
# ax.set_ylabel('Rolling Average ($)')
# ax.grid(True, alpha=0.3)
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()
#
# # 24. Average Days Between Payments per Consumer
# fig, ax = plt.subplots(figsize=(10, 6))
# ax.hist(average_days_between_payments, bins=50, alpha=0.7, color='orange', edgecolor='black')
# ax.set_title('Distribution of Average Days Between Payments per Consumer', fontsize=16, fontweight='bold')
# ax.set_xlabel('Average Days Between Payments')
# ax.set_ylabel('Number of Consumers')
# min_val = int(average_days_between_payments.min())
# max_val = int(average_days_between_payments.max())
# ax.set_xticks(np.arange(min_val, max_val + 1, 10))
# ax.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()
#
# # 25. Payment Frequency Distribution
# fig, ax = plt.subplots(figsize=(10, 6))
# ax.hist(payment_frequency_per_consumer, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
# ax.set_title('Distribution of Payment Frequency per Consumer', fontsize=16, fontweight='bold')
# ax.set_xlabel('Number of Payments')
# ax.set_ylabel('Number of Consumers')
# ax.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()
#
# # 26. Total Payments per Consumer Distribution
# fig, ax = plt.subplots(figsize=(10, 6))
# ax.hist(total_payments_per_consumer, bins=50, alpha=0.7, color='salmon', edgecolor='black')
# ax.set_title('Distribution of Total Payments per Consumer', fontsize=16, fontweight='bold')
# ax.set_xlabel('Total Payment Amount ($)')
# ax.set_ylabel('Number of Consumers')
# ax.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()
#
# # 27. Payment Amount Distribution (All Payments)
# fig, ax = plt.subplots(figsize=(10, 6))
# ax.hist(df['amount'], bins=50, alpha=0.7, color='lightblue', edgecolor='black')
# ax.set_title('Distribution of Individual Payment Amounts', fontsize=16, fontweight='bold')
# ax.set_xlabel('Payment Amount ($)')
# ax.set_ylabel('Number of Payments')
# ax.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.show()
#
# # 28. Box Plot of Payment Amounts by Year
# if len(total_payments_per_year) > 1:
#     fig, ax = plt.subplots(figsize=(10, 6))
#     df.boxplot(column='amount', by='year', ax=ax)
#     ax.set_title('Payment Amount Distribution by Year', fontsize=16, fontweight='bold')
#     ax.set_xlabel('Year')
#     ax.set_ylabel('Payment Amount ($)')
#     plt.suptitle('')  # Remove default title
#     plt.tight_layout()
#     plt.show()

# Summary Statistics
print("=" * 60)
print("FINANCIAL STATISTICS SUMMARY")
print("=" * 60)
print(f"Total number of plots created: 28")
print(f"Total payment amount: {total_payments_all_time:,.2f} UZS")
print(f"Total number of payments: {len(df):,}")
print(f"Total number of consumers: {len(total_payments_per_consumer):,}")
print(f"Date range: {df['payment_date'].min().strftime('%Y-%m-%d')} to {df['payment_date'].max().strftime('%Y-%m-%d')}")
print(f"Average payment amount: {df['amount'].mean():.2f} UZS")
print(f"Median payment amount: {df['amount'].median():.2f} UZS")
print(f"Average payments per consumer: {payment_frequency_per_consumer.mean():.1f}")
print(f"Average days between payments: {average_days_between_payments.mean():.1f}")
print(f"Top consumer total payments: {top_10_consumers_by_amount.iloc[0]:,.2f} UZS")
print(f"Most frequent payer made {top_10_frequent_payers.iloc[0]} payments")
print("=" * 60)