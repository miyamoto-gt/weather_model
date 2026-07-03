import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score

# データ取得
df_weather = pd.read_csv("improvement_data/weather1996~2006.csv")
print("--- 欠損値チェック ---")
print(df_weather.isnull().sum())

# 前処理
df_weather["MinTemp"] = df_weather["MinTemp"].ffill()
df_weather["AvgTemp"] = df_weather["AvgTemp"].ffill()
df_weather["TotalPrecip"] = df_weather["TotalPrecip"].fillna(0)
df_weather["SolarHours"] = df_weather["SolarHours"].ffill()
df_weather["AvgWindSpeed"] = df_weather["AvgWindSpeed"].ffill()
df_weather["vapor_pressure"] = df_weather["vapor_pressure"].ffill()
df_weather= df_weather.dropna(subset="AvgCloud")

# 目的変数（翌日の雨フラグ）の作成
df_weather["next_day_weather"] = (df_weather["TotalPrecip"] > 0).astype(int).shift(-1)
df = df_weather.drop(df_weather.index[-1]).copy()
df["next_day_weather"] = df["next_day_weather"].astype(int)

# 特徴量と目的変数の分離

element_name = ["Month","MinTemp","AvgTemp", "TotalPrecip", "vapor_pressure","SolarHours","AvgCloud"]
explanatory_variables = df[element_name]
objective_variable = df["next_day_weather"]

X_all_const = sm.add_constant(explanatory_variables)

X_train, X_test, y_train, y_test = train_test_split(
    X_all_const, objective_variable, test_size=0.2, shuffle=False
)

model = sm.Logit(y_train, X_train)
result = model.fit()
print(result.summary())

y_test_prob = result.predict(X_test)
y_test_pred = (y_test_prob >= 0.5).astype(int)

print("混同行列")
improvement = confusion_matrix(y_test, y_test_pred)
print(improvement)

accuracy = accuracy_score(y_test, y_test_pred)
print(f"テストデータの精度：{accuracy * 100:.2f}%")

precision = precision_score(y_test, y_test_pred)
print(f"テストデータの適合率：{precision * 100:.2f}%")

today_weather = {
    "Month": 6,
    "MinTemp": 18.0,
    "AvgTemp": 23.0,
    "TotalPrecip": 0.0,
    "vapor_pressure": 13.0,
    "SolarHours": 6.0,
    "AvgCloud": 5.0
}
df_today = pd.DataFrame([today_weather], columns=element_name)

df_today_const = sm.add_constant(df_today, has_constant='add')
df_today_const = df_today_const[X_train.columns]

prediction = result.predict(df_today_const)
print(f"\n明日の雨の確率: {prediction.iloc[0] * 100:.1f}%")
