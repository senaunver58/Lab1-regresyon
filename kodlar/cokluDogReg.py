import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_excel(r'c:\Users\bülent\Desktop\DenetimliLab1\kodlar\CarSales.xlsx')

features = ['Horsepower', 'Engine_size', 'Curb_weight']
target = 'Price_in_thousands'

df_clean = df[features + [target]].dropna()

X = df_clean[features]
y = df_clean[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("-" * 30)
print(f"MODEL PERFORMANS SONUÇLARI")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-Squared (R2): {r2:.4f}")
print("-" * 30)

plt.figure(figsize=(10, 6))

sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color='blue', label='Tahminler')

max_val = max(max(y_test), max(y_pred))
min_val = min(min(y_test), min(y_pred))
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', lw=2, label='İdeal Doğru (y=x)')

plt.xlabel('Gerçek Fiyat Değerleri (Bin $)')
plt.ylabel('Tahmin Edilen Fiyat Değerleri (Bin $)')
plt.title('Gerçek vs Tahmin Edilen Değerler (Çoklu Doğrusal Regresyon)')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)

plt.show()