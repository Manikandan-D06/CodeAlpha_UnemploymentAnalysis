# 📊 Unemployment Analysis with Python
### CodeAlpha Data Science Internship — Task 2

---

## 📌 Project Overview

In this project, I analyzed unemployment trends in India using Python as part of my CodeAlpha Data Science Internship. The project uses real-world data spanning *May 2019 to October 2020* to study how unemployment rates changed across different regions, areas (Rural vs Urban), and time periods. I used data visualization and statistical analysis to understand the significant impact of the *Covid-19 pandemic* on employment trends and to extract meaningful insights from the data.
---

## 📂 Project Structure

```
CodeAlpha_UnemploymentAnalysis/
├── unemployment_analysis.py       # Main analysis script
├── unemployment_rate.csv          # Merged dataset (1,008 records)
├── 01_national_trend.png          # National unemployment trend over time
├── 02_precovid_vs_covid.png       # Pre-Covid vs Covid era comparison
├── 03_region_unemployment.png     # Region-wise average unemployment
├── 04_seasonal_pattern.png        # Monthly seasonal pattern
├── 05_heatmap_region_year.png     # Region × Year heatmap
├── 06_correlation_heatmap.png     # Feature correlation heatmap
├── 07_rural_vs_urban.png          # Rural vs Urban comparison
└── README.md                      # Project documentation
```

---

## 📁 Dataset

| Property | Details |
|---|---|
| **Source** | CodeAlpha (provided dataset) |
| **Files merged** | `Unemployment in India.csv` + `Unemployment_Rate_upto_11_2020.csv` |
| **Total Records** | 1,008 rows |
| **Date Range** | May 2019 – October 2020 |
| **Coverage** | 28 Indian states/regions |

**Columns:**
- `Region` — Indian state/region name
- `Date` — Month of observation
- `Frequency` — Data collection frequency (Monthly)
- `Estimated Unemployment Rate (%)` — Target variable
- `Estimated Employed` — Number of employed individuals
- `Estimated Labour Participation Rate (%)` — Labour force participation
- `Area` — Rural or Urban classification

---

## 🔧 Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, cleaning, manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Chart creation and styling |
| `seaborn` | Statistical visualizations (heatmaps, box plots) |
| `scipy` | Statistical hypothesis testing (Welch's t-test) |

---

## ▶️ How to Run

**1. Install dependencies:**
```bash
pip install pandas numpy matplotlib seaborn scipy
```

**2. Clone the repository:**
```bash
git clone https://github.com/Manikandan-D06/CodeAlpha_UnemploymentAnalysis.git
cd CodeAlpha_UnemploymentAnalysis
```

**3. Run the analysis:**
```bash
python unemployment_analysis.py
```

All 7 charts will be saved automatically as PNG files in the same folder.

---

## 📊 Analysis Performed

### 🔹 Data Cleaning & Preprocessing
- Stripped whitespace from column names
- Parsed and sorted dates
- Removed duplicate records
- Filled missing values with column median
- Engineered features: `Year`, `Month`, `Quarter`, `Covid_Period` flag

### 🔹 Exploratory Data Analysis
- Descriptive statistics of unemployment rate
- Feature correlation matrix

### 🔹 Visualizations (7 Charts)
1. **National Trend** — Monthly unemployment rate with Covid-19 period highlighted
2. **Pre-Covid vs Covid Era** — Box plot comparison of distributions
3. **Region-wise Unemployment** — Horizontal bar chart ranked by average rate
4. **Seasonal Pattern** — Average unemployment by month across all years
5. **Region × Year Heatmap** — State-level breakdown across years
6. **Correlation Heatmap** — Relationships between all numeric features
7. **Rural vs Urban** — Side-by-side trend comparison over time

### 🔹 Statistical Testing
- **Welch's t-test** comparing Pre-Covid vs Covid-era unemployment rates
- Reports t-statistic, p-value, and conclusion on statistical significance

---

## 💡 Key Insights

- Unemployment rate **surged sharply from April 2020** following Covid-19 lockdowns
- The Covid era saw a statistically significant increase in unemployment (p < 0.05)
- **Urban areas** were more severely impacted than rural areas during the pandemic
- Significant variation exists across states, with some regions consistently above the national average
- Seasonal patterns show unemployment tends to fluctuate by 1–2 percentage points across months

---

## 📈 Results

The analysis successfully identified unemployment trends before and during the Covid-19 pandemic. Visualizations and statistical testing confirmed a significant increase in unemployment rates during the pandemic period, with urban regions experiencing a stronger impact than rural regions.

---

## 🙋 Author

MANIKANDAN D
Data Science Intern — CodeAlpha
📧 Email: manikandan030627@gmail.com
🔗 LinkedIn: www.linkedin.com/in/manikandand06
🐙 GitHub: https://github.com/Manikandan-D06

---

## 🏢 About CodeAlpha

CodeAlpha is a leading software development company specializing in data-driven innovation and AI solutions.
🌐 [www.codealpha.tech](https://www.codealpha.tech)
