import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_excel(r'c:\Users\bülent\Desktop\DenetimliLab1\kodlar\CarSales.xlsx')

features = ['Engine_size', 'Horsepower', 'Curb_weight', 'Wheelbase', 
            'Width', 'Length', 'Fuel_capacity', 'Fuel_efficiency']
target = 'Price_in_thousands'


data = df[features + [target]].dropna()

X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


alphas = np.logspace(-3, 3, 100) 
ridge_cv = RidgeCV(alphas=alphas, cv=5)
ridge_cv.fit(X_train_scaled, y_train)

best_alpha = ridge_cv.alpha_
print(f"Seçilen En İyi Alpha (Ceza) Parametresi: {best_alpha:.4f}")

y_pred = ridge_cv.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Ortalama Kare Hatası (MSE): {mse:.2f}")
print(f"R-Kare (R^2) Skoru: {r2:.4f}")

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.6, edgecolors='k')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2) # İdeal tahmin çizgisi
plt.xlabel('Gerçek Fiyatlar')
plt.ylabel('Tahmin Edilen Fiyatlar')
plt.title('Gerçek vs Tahmin Edilen Değerler (Ridge Regression)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('actual_vs_predicted.png')
plt.close()

plt.figure(figsize=(10, 5))
sns.barplot(x=features, y=ridge_cv.coef_)
plt.xticks(rotation=45)
plt.title('Ridge Regresyon Katsayıları (Özellik Etkileri)')
plt.ylabel('Katsayı Büyüklüğü')
plt.tight_layout()
plt.savefig('coefficients.png')
plt.close()