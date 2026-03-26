import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_excel(r'c:\Users\bülent\Desktop\DenetimliLab1\kodlar\CarSales.xlsx')

df_subset = df[['Horsepower', 'Price_in_thousands']].copy()

#Eksik veri setlerini çıkartmak
df_subset.dropna(inplace=True)

#tür dönüşümü yapıyorum ( garantiye alamk için)
df_subset['Horsepower'] = pd.to_numeric(df_subset['Horsepower'], errors='coerce')
df_subset['Price_in_thousands'] = pd.to_numeric(df_subset['Price_in_thousands'], errors='coerce')
df_subset.dropna(inplace=True)

X = df_subset[['Horsepower']]
y = df_subset[['Price_in_thousands']]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

mse = mean_absolute_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2): {r2:.4f}")

plt.figure(figsize=(10, 6))
sns.scatterplot(x='Horsepower', y='Price_in_thousands', data=df_subset, color='blue', label='Gerçek Veri')

plt.plot(X, y_pred, color='red', linewidth=2, label='Regresyon Doğrusu')

plt.title('Beygir Gücü (Horsepower) ve Fiyat (Price) Arasındaki İlişki')
plt.xlabel('Beygir Gücü (Horsepower)')
plt.ylabel('Fiyat (Bin Dolar)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.show()
