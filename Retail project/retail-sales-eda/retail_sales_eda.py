"""
Retail Sales Exploratory Data Analysis
Author: Minahil Nasir
Dataset: 50,000+ row retail sales dataset
Tools: Python, Pandas, NumPy, Seaborn, Matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
def load_data(filepath="retail_sales_data.csv"):
    df = pd.read_csv(filepath, parse_dates=['Date'])
    print(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────
def clean_data(df):
    print("\n--- DATA CLEANING ---")
    print(f"Missing values before:\n{df.isnull().sum()}")

    # Drop duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"Duplicates removed: {before - len(df)}")

    # Fill missing numeric values with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill missing categorical with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Correct data types
    if 'Quantity' in df.columns:
        df['Quantity'] = df['Quantity'].astype(int)
    if 'Price' in df.columns:
        df['Price'] = df['Price'].astype(float)
    if 'Date' in df.columns and df['Date'].dtype == 'object':
        df['Date'] = pd.to_datetime(df['Date'])

    print(f"Missing values after:\n{df.isnull().sum()}")
    print(f"Clean dataset shape: {df.shape}")
    return df


# ─────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────
def feature_engineering(df):
    if 'Date' in df.columns:
        df['Month'] = df['Date'].dt.month
        df['Month_Name'] = df['Date'].dt.strftime('%b')
        df['Year'] = df['Date'].dt.year
        df['Quarter'] = df['Date'].dt.quarter
        df['DayOfWeek'] = df['Date'].dt.day_name()

    if 'Quantity' in df.columns and 'Price' in df.columns:
        df['Revenue'] = df['Quantity'] * df['Price']

    return df


# ─────────────────────────────────────────
# 4. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────
def run_eda(df):
    print("\n--- BASIC STATISTICS ---")
    print(df.describe())

    sns.set_theme(style="whitegrid", palette="muted")
    fig_size = (12, 6)

    # ── 4.1 Sales Trend Over Time ──
    if 'Date' in df.columns and 'Revenue' in df.columns:
        monthly = df.groupby(df['Date'].dt.to_period('M'))['Revenue'].sum().reset_index()
        monthly['Date'] = monthly['Date'].dt.to_timestamp()

        plt.figure(figsize=fig_size)
        plt.plot(monthly['Date'], monthly['Revenue'], marker='o', linewidth=2, color='steelblue')
        plt.title('Monthly Sales Revenue Trend', fontsize=15, fontweight='bold')
        plt.xlabel('Month')
        plt.ylabel('Total Revenue')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('plots/01_monthly_sales_trend.png', dpi=150)
        plt.show()
        print("Plot saved: 01_monthly_sales_trend.png")

    # ── 4.2 Revenue by Product Category ──
    if 'Category' in df.columns and 'Revenue' in df.columns:
        cat_rev = df.groupby('Category')['Revenue'].sum().sort_values(ascending=False)

        plt.figure(figsize=fig_size)
        sns.barplot(x=cat_rev.values, y=cat_rev.index, palette='viridis')
        plt.title('Revenue by Product Category', fontsize=15, fontweight='bold')
        plt.xlabel('Total Revenue')
        plt.ylabel('Category')
        plt.tight_layout()
        plt.savefig('plots/02_revenue_by_category.png', dpi=150)
        plt.show()
        print("Plot saved: 02_revenue_by_category.png")

    # ── 4.3 Seasonal Patterns (Quarterly) ──
    if 'Quarter' in df.columns and 'Revenue' in df.columns:
        quarterly = df.groupby('Quarter')['Revenue'].sum()

        plt.figure(figsize=(8, 5))
        sns.barplot(x=quarterly.index, y=quarterly.values, palette='coolwarm')
        plt.title('Quarterly Revenue – Seasonal Patterns', fontsize=15, fontweight='bold')
        plt.xlabel('Quarter')
        plt.ylabel('Total Revenue')
        plt.tight_layout()
        plt.savefig('plots/03_quarterly_revenue.png', dpi=150)
        plt.show()
        print("Plot saved: 03_quarterly_revenue.png")

    # ── 4.4 Correlation Heatmap ──
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] > 1:
        plt.figure(figsize=(10, 7))
        sns.heatmap(num_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', square=True)
        plt.title('Correlation Heatmap', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig('plots/04_correlation_heatmap.png', dpi=150)
        plt.show()
        print("Plot saved: 04_correlation_heatmap.png")

    # ── 4.5 Revenue Distribution ──
    if 'Revenue' in df.columns:
        plt.figure(figsize=fig_size)
        sns.histplot(df['Revenue'], kde=True, bins=50, color='steelblue')
        plt.title('Revenue Distribution', fontsize=15, fontweight='bold')
        plt.xlabel('Revenue')
        plt.tight_layout()
        plt.savefig('plots/05_revenue_distribution.png', dpi=150)
        plt.show()
        print("Plot saved: 05_revenue_distribution.png")

    # ── 4.6 Outlier Detection – Box Plot ──
    if 'Revenue' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(y=df['Revenue'], color='lightcoral')
        plt.title('Revenue Outlier Detection (Box Plot)', fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.savefig('plots/06_revenue_boxplot.png', dpi=150)
        plt.show()
        print("Plot saved: 06_revenue_boxplot.png")

    # ── 4.7 Top 10 Products by Revenue ──
    if 'Product' in df.columns and 'Revenue' in df.columns:
        top10 = df.groupby('Product')['Revenue'].sum().nlargest(10)

        plt.figure(figsize=fig_size)
        sns.barplot(x=top10.values, y=top10.index, palette='magma')
        plt.title('Top 10 Products by Revenue', fontsize=15, fontweight='bold')
        plt.xlabel('Total Revenue')
        plt.tight_layout()
        plt.savefig('plots/07_top10_products.png', dpi=150)
        plt.show()
        print("Plot saved: 07_top10_products.png")


# ─────────────────────────────────────────
# 5. BUSINESS INSIGHTS SUMMARY
# ─────────────────────────────────────────
def business_insights(df):
    print("\n════════════════════════════════════")
    print("       BUSINESS INSIGHTS SUMMARY    ")
    print("════════════════════════════════════")

    if 'Revenue' in df.columns:
        print(f"Total Revenue       : PKR {df['Revenue'].sum():,.2f}")
        print(f"Average Order Value : PKR {df['Revenue'].mean():,.2f}")
        print(f"Max Single Sale     : PKR {df['Revenue'].max():,.2f}")

    if 'Category' in df.columns and 'Revenue' in df.columns:
        top_cat = df.groupby('Category')['Revenue'].sum().idxmax()
        print(f"Best Performing Category: {top_cat}")

    if 'Month_Name' in df.columns and 'Revenue' in df.columns:
        top_month = df.groupby('Month_Name')['Revenue'].sum().idxmax()
        print(f"Peak Sales Month    : {top_month}")

    if 'Quarter' in df.columns and 'Revenue' in df.columns:
        top_q = df.groupby('Quarter')['Revenue'].sum().idxmax()
        print(f"Highest Revenue Quarter: Q{top_q}")

    print("════════════════════════════════════\n")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.makedirs("plots", exist_ok=True)

    # ── Generate sample data if no CSV present ──
    if not os.path.exists("retail_sales_data.csv"):
        print("Generating sample dataset (50,000 rows)…")
        np.random.seed(42)
        n = 50_000
        categories = ['Electronics', 'Clothing', 'Groceries', 'Home & Garden',
                       'Sports', 'Books', 'Beauty', 'Toys', 'Furniture', 'Automotive']
        products = [f"Product_{i}" for i in range(1, 101)]
        sample = pd.DataFrame({
            'Date'    : pd.date_range('2022-01-01', periods=n, freq='H')[:n],
            'Product' : np.random.choice(products, n),
            'Category': np.random.choice(categories, n),
            'Quantity': np.random.randint(1, 20, n),
            'Price'   : np.round(np.random.uniform(10, 5000, n), 2),
            'Region'  : np.random.choice(['North', 'South', 'East', 'West'], n),
        })
        # Inject some missing values & duplicates for cleaning demo
        sample.loc[np.random.choice(n, 500, replace=False), 'Price'] = np.nan
        sample.loc[np.random.choice(n, 200, replace=False), 'Category'] = np.nan
        sample = pd.concat([sample, sample.sample(300)], ignore_index=True)
        sample.to_csv("retail_sales_data.csv", index=False)
        print("Sample CSV created: retail_sales_data.csv")

    df = load_data("retail_sales_data.csv")
    df = clean_data(df)
    df = feature_engineering(df)
    run_eda(df)
    business_insights(df)
