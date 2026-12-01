import pandas as pd
from datetime import date

# 1) Load
df = pd.read_csv("bmw_cars_market_dataset_synthetic.csv")
print("=== BEFORE CLEANING ===")
print("Shape:", df.shape)
print("Missing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 2) Drop columns we don't need
df = df.drop(columns=["co2_emissions_g_km", "country_sold", "color"])

# 3) Handle missing values
df["transmission"] = df["transmission"].fillna(df["transmission"].mode()[0])
df["fuel_consumption_l_per_100km"] = df["fuel_consumption_l_per_100km"].fillna(
    df["fuel_consumption_l_per_100km"].median()
)
df["service_history"] = df["service_history"].fillna("Unknown")
df["accident_history"] = df["accident_history"].fillna("Unknown")
df["owner_count"] = df["owner_count"].fillna(df["owner_count"].mode()[0])
df["engine_size"] = df["engine_size"].ffill()

# 4) Handle outliers (IQR clipping)
for col in ["engine_size", "horsepower", "mileage_km", "fuel_consumption_l_per_100km"]:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

# 5) Feature engineering
df["car_age"] = date.today().year - df["year"]
df["price_per_horsepower"] = df["price_usd"] / df["horsepower"]
df["mileage_per_year"] = df["mileage_km"] / df["car_age"].replace(0, 1)
df["engine_efficiency"] = df["horsepower"] / df["engine_size"].replace(0, float("nan"))

# 6) Encode categorical columns
categorical_cols = ["model", "fuel_type", "transmission", "drivetrain",
                    "body_type", "service_history", "accident_history"]
df = pd.get_dummies(df, columns=categorical_cols, dtype=int)

# 7) Save + report
df.to_csv("bmw_cleaned.csv", index=False)
print("\n=== AFTER CLEANING ===")
print("Shape:", df.shape)
print("Missing values left:", int(df.isnull().sum().sum()))
print(df[["car_id", "year", "engine_size", "horsepower", "price_usd", "car_age"]].head())
print("\nDone! Cleaned data saved to bmw_cleaned.csv")
