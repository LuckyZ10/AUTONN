import numpy as np
import pandas as pd
from pathlib import Path

FIXTURES = Path(__file__).parent.parent / "tests" / "fixtures"
FIXTURES.mkdir(parents=True, exist_ok=True)
np.random.seed(42)

# 1. Iris
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
df_iris = iris.frame
df_iris.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
df_iris["species"] = df_iris["species"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
df_iris.to_csv(FIXTURES / "iris.csv", index=False)

# 2. Housing
n = 500
area = np.random.normal(120, 40, n).clip(30, 300)
bedrooms = np.random.poisson(2.5, n).clip(1, 6)
age = np.random.exponential(20, n).clip(0, 80)
distance_city = np.random.exponential(15, n).clip(1, 50)
price = area * 500 + bedrooms * 20000 - age * 1000 - distance_city * 3000 + np.random.normal(0, 30000, n)
df_house = pd.DataFrame({"area": area, "bedrooms": bedrooms, "age": age, "distance_city": distance_city, "price": price.astype(int)})
df_house.to_csv(FIXTURES / "housing.csv", index=False)

# 3. Air Passengers (经典 Box-Jenkins 数据)
dates = pd.date_range("1949-01", periods=144, freq="MS")
t = np.arange(144)
passengers = np.round(100 * np.exp(0.01 * t) * (1 + 0.3 * np.sin(2 * np.pi * t / 12)) + np.random.normal(0, 10, 144)).astype(int)
df_air = pd.DataFrame({"date": dates, "passengers": passengers})
df_air.to_csv(FIXTURES / "air_passengers.csv", index=False)

# 4. Wine Quality
n = 600
df_wine = pd.DataFrame({
    "fixed_acidity": np.random.normal(8.3, 1.7, n).clip(3, 16),
    "volatile_acidity": np.random.normal(0.53, 0.18, n).clip(0.1, 1.6),
    "citric_acid": np.random.normal(0.27, 0.2, n).clip(0, 1),
    "residual_sugar": np.random.exponential(5, n).clip(0.9, 30),
    "chlorides": np.random.normal(0.087, 0.05, n).clip(0.01, 0.6),
    "free_sulfur_dioxide": np.random.exponential(15, n).clip(1, 70),
    "total_sulfur_dioxide": np.random.exponential(45, n).clip(6, 200),
    "density": np.random.normal(0.996, 0.002, n).clip(0.99, 1.004),
    "pH": np.random.normal(3.31, 0.15, n).clip(2.7, 4),
    "sulphates": np.random.normal(0.66, 0.17, n).clip(0.3, 2),
    "alcohol": np.random.normal(10.4, 1.1, n).clip(8, 15),
    "quality": np.random.poisson(5.6, n).clip(3, 8),
})
df_wine.to_csv(FIXTURES / "wine_quality.csv", index=False)

# 5. Titanic
n = 850
survived = np.random.binomial(1, 0.38, n)
pclass = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
sex = np.random.choice(["male", "female"], n, p=[0.65, 0.35])
age = np.random.normal(30, 12, n).clip(0.4, 80)
age[np.random.choice(n, int(n * 0.15), replace=False)] = np.nan  # 15% missing
sibsp = np.random.poisson(0.5, n).clip(0, 5)
parch = np.random.poisson(0.4, n).clip(0, 4)
fare = np.where(pclass == 1, np.random.normal(85, 40, n),
       np.where(pclass == 2, np.random.normal(20, 10, n),
                np.random.normal(13, 7, n))).clip(0)
embarked = np.random.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09])
embarked[np.random.choice(n, int(n * 0.03), replace=False)] = np.nan  # 3% missing
df_titanic = pd.DataFrame({
    "passenger_id": range(1, n + 1),
    "survived": survived,
    "pclass": pclass,
    "sex": sex,
    "age": age,
    "sibsp": sibsp,
    "parch": parch,
    "fare": np.round(fare, 2),
    "embarked": embarked,
})
df_titanic.to_csv(FIXTURES / "titanic.csv", index=False)

print("All fixtures generated!")
