# 🛒 Retail Sales Exploratory Data Analysis

**Author:** Minahil Nasir  
**Year:** 2024  
**Tools:** Python, Pandas, NumPy, Seaborn, Matplotlib

---

## 📌 Project Overview

This project performs a full Exploratory Data Analysis (EDA) on a 50,000+ row retail sales dataset. The goal is to uncover sales trends, seasonal patterns, and actionable business insights across 10+ product categories.

---

## 📁 Project Structure

```
retail-sales-eda/
│
├── retail_sales_eda.py       # Main EDA script
├── retail_sales_data.csv     # Dataset (auto-generated if not present)
├── plots/                    # Output visualizations
│   ├── 01_monthly_sales_trend.png
│   ├── 02_revenue_by_category.png
│   ├── 03_quarterly_revenue.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_revenue_distribution.png
│   ├── 06_revenue_boxplot.png
│   └── 07_top10_products.png
└── README.md
```

---

## 🔍 Key Steps

### 1. Data Cleaning
- Handled 500+ missing values in numeric and categorical columns
- Removed 300 duplicate rows
- Corrected data types (dates, integers, floats)

### 2. Feature Engineering
- Extracted Month, Quarter, Year, Day of Week from Date
- Calculated Revenue = Quantity × Price

### 3. Exploratory Data Analysis
| Plot | Description |
|------|-------------|
| Monthly Trend | Line chart of revenue over time |
| Category Revenue | Bar chart across 10 product categories |
| Seasonal Patterns | Quarterly revenue comparison |
| Correlation Heatmap | Relationships between numeric features |
| Distribution Plot | Revenue distribution with KDE |
| Box Plot | Outlier detection in revenue |
| Top 10 Products | Best-selling products by revenue |

### 4. Business Insights
- Identified top-performing product categories
- Detected peak sales months and quarters
- Flagged outliers affecting average order value

---

## ⚙️ How to Run

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn

# Run the script
python retail_sales_eda.py
```

> If no CSV file is found, the script automatically generates a 50,000-row sample dataset.

---

## 📊 Sample Insights

- **Best Category:** Electronics (highest revenue share)
- **Peak Month:** November (seasonal demand spike)
- **Top Quarter:** Q4 (holiday season surge)
- **Outliers Detected:** High-value bulk orders skewing average

---

## 🛠️ Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
```
