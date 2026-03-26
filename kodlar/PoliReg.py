import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_excel(r'c:\Users\bülent\Desktop\DenetimliLab1\kodlar\CarSales.xlsx')

features = ['Horsepower', 'Engine_size', 'Curb_weight']
target = 'Price_in_thousands'

df_clean = df[features + [target]].dropna()

X = df_clean[features]
y = df_clean[target]

poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

y_pred = model.predict(X_poly)

mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"Model Performans Metrikleri:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2): {r2:.2f}")

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, col in enumerate(features):
    
    axes[i].scatter(df_clean[col], y, color='dodgerblue', alpha=0.6, edgecolors='w', s=50, label='Gerçek Veri')
    
    x_range = np.linspace(X[col].min(), X[col].max(), 100)
    X_synthetic = pd.DataFrame(index=range(100), columns=features)
    

    for c in features:
        if c == col:
            X_synthetic[c] = x_range
        else:
            X_synthetic[c] = X[c].mean()
            
    y_synthetic_pred = model.predict(poly.transform(X_synthetic))
    
    axes[i].plot(x_range, y_synthetic_pred, color='crimson', linewidth=2.5, label='3. Derece Polinomal Eğri')
    
    axes[i].set_xlabel(col, fontsize=12)
    axes[i].set_ylabel('Fiyat (Bin $)', fontsize=12)
    axes[i].set_title(f'{col} ve Fiyat İlişkisi', fontsize=14, fontweight='bold')
    axes[i].legend()

plt.tight_layout()
plt.show()