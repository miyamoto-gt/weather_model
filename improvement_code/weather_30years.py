import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# データの結合
df1 = pd.read_csv("improvement_data/weather1996~2006.csv")
df2 = pd.read_csv("improvement_data/weather2006~2016.csv")
df3 = pd.read_csv("improvement_data/weather2016~2026.csv")
df_weather = pd.concat([df1, df2, df3], ignore_index=True)
print(df_weather.isnull().sum())

# 前処理
df_weather["Month"] = df_weather["Month"].ffill()
df_weather["MinTemp"] = df_weather["MinTemp"].ffill()
df_weather["AvgTemp"] = df_weather["AvgTemp"].ffill()
df_weather["AvgWindSpeed"] = df_weather["AvgWindSpeed"].ffill()
df_weather["vapor_pressure"] = df_weather["vapor_pressure"].ffill()
df_weather= df_weather.dropna(subset="AvgCloud")
df_weather["vapor_pressure"] = df_weather["vapor_pressure"].fillna(df_weather["vapor_pressure"].mean())
df_weather = df_weather.dropna(subset=["Day", "TotalPrecip", "SolarHours"])
df_weather[["Day", "Month"]] = df_weather[["Day", "Month"]].astype(int)

# 目的変数
df_weather["next_day_weather"] = (df_weather["TotalPrecip"] > 0).astype(int).shift(-1)

df = df_weather.drop(df_weather.index[-1]).copy()
df["next_day_weather"] = df["next_day_weather"].astype(int)

# 特徴量
element_name = ["Month","MinTemp","AvgTemp", "TotalPrecip", "vapor_pressure","SolarHours","AvgCloud"]
X = df[element_name]
y = df["next_day_weather"]

# 定数項追加
X_const = sm.add_constant(X)


# 時系列分割（過学習チェック）
X_train, X_test, y_train, y_test = train_test_split(X_const, y,test_size=0.2,shuffle=False)



# モデル
model = sm.Logit(y_train, X_train)
result = model.fit()
print(result.summary())


# テスト評価
y_test_prob = result.predict(X_test)
y_test_pred = (y_test_prob >= 0.6).astype(int)

print("混同行列")
test = confusion_matrix(y_test, y_test_pred)
print(test)

accuracy = (test[0][0] + test[1][1]) / test.sum()
print(f"テスト精度：{accuracy * 100:.2f}%")

precision = test[1][1] / (test[1][1] + test[0][1])
print(f"適合率：{precision * 100:.2f}%")



# 明日の天気の予測
today_weather = {
    "Month": 6,
    "MinTemp": 18.0,
    "AvgTemp": 23.0,
    "TotalPrecip": 0.0,
    "vapor_pressure": 13.0,
    "SolarHours": 6.0,
    "AvgCloud":5.0
}

df_today = pd.DataFrame([today_weather], columns=element_name)

df_today_const = df_today.copy()
df_today_const.insert(0, "const", 1.0)
df_today_const = df_today_const[X_const.columns]

prediction = result.predict(df_today_const)
print(f"明日の雨の確率：{prediction.iloc[0] * 100:.1f}%")