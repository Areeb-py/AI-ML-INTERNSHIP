# EDA report: Telco customer churn

7,043 customers, 21 columns. Overall churn rate: **26.5%**.

## Numeric columns

| Column | Mean | Median | Std | Skewness | IQR outliers |
|---|---:|---:|---:|---:|---:|
| tenure | 32.37 | 29.00 | 24.56 | 0.24 | 0 |
| MonthlyCharges | 64.76 | 70.35 | 30.09 | -0.22 | 0 |
| TotalCharges | 2,279.73 | 1,394.55 | 2,266.79 | 0.96 | 0 |

## Correlation

| Pair | Pearson r |
|---|---:|
| tenure - TotalCharges | 0.83 |
| MonthlyCharges - TotalCharges | 0.65 |
| tenure - MonthlyCharges | 0.25 |
| tenure - Churn | -0.35 |
| MonthlyCharges - Churn | 0.19 |
| TotalCharges - Churn | -0.20 |

## Strength of the link with churn (Cramer's V)

| Column | Cramer's V |
|---|---:|
| Contract | 0.410 |
| OnlineSecurity | 0.347 |
| TechSupport | 0.343 |
| InternetService | 0.322 |
| PaymentMethod | 0.303 |
| OnlineBackup | 0.292 |
| DeviceProtection | 0.282 |
| StreamingMovies | 0.231 |
| StreamingTV | 0.231 |
| PaperlessBilling | 0.192 |
| Dependents | 0.164 |
| SeniorCitizen | 0.151 |
| Partner | 0.150 |
| MultipleLines | 0.040 |
| PhoneService | 0.012 |
| gender | 0.009 |

## Churn rate by group

| Group | Customers | Churn rate |
|---|---:|---:|
| Contract = Month-to-month | 3,875 | 42.7% |
| Contract = One year | 1,473 | 11.3% |
| Contract = Two year | 1,695 | 2.8% |
| InternetService = DSL | 2,421 | 19.0% |
| InternetService = Fiber optic | 3,096 | 41.9% |
| InternetService = No | 1,526 | 7.4% |
| PaymentMethod = Bank transfer (automatic) | 1,544 | 16.7% |
| PaymentMethod = Credit card (automatic) | 1,522 | 15.2% |
| PaymentMethod = Electronic check | 2,365 | 45.3% |
| PaymentMethod = Mailed check | 1,612 | 19.1% |
| OnlineSecurity = No | 3,498 | 41.8% |
| OnlineSecurity = No internet service | 1,526 | 7.4% |
| OnlineSecurity = Yes | 2,019 | 14.6% |
| SeniorCitizen = No | 5,901 | 23.6% |
| SeniorCitizen = Yes | 1,142 | 41.7% |
| gender = Female | 3,488 | 26.9% |
| gender = Male | 3,555 | 26.2% |
| tenure 0-12 months | 2,186 | 47.4% |
| tenure 13-24 months | 1,024 | 28.7% |
| tenure 25-48 months | 1,594 | 20.4% |
| tenure 49-72 months | 2,239 | 9.5% |
