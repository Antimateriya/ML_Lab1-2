import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls"
df = pd.read_excel(url)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

def compute_cost(X, y, w, b):
    m = X.shape[0]
    f_wb = np.dot(X, w) + b
    cost = np.sum((f_wb - y) ** 2)
    return cost / (2 * m)

def compute_gradient(X, y, w, b):
    m = X.shape[0]
    err = (np.dot(X, w) + b) - y
    dj_dw = np.dot(X.T, err) / m
    dj_db = np.sum(err) / m
    return dj_dw, dj_db

def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    J_history = []
    w = w_in.copy()
    b = b_in
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        if i % 100 == 0:
            J_history.append(compute_cost(X, y, w, b))
    return w, b, J_history

w_init = np.zeros(X_train.shape[1])
b_init = 0
alpha = 0.01
iterations = 5000

w_final, b_final, J_hist = gradient_descent(X_train_norm, y_train, w_init, b_init, alpha, iterations)

y_pred_test = np.dot(X_test_norm, w_final) + b_final

mse = np.mean((y_test - y_pred_test)**2)
mae = np.mean(np.abs(y_test - y_pred_test))
r2 = 1 - (np.sum((y_test - y_pred_test)**2) / np.sum((y_test - np.mean(y_test))**2))

print(f"MSE: {mse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(J_hist)
ax1.set_title('Зміна функції вартості (J)')
ax1.set_xlabel('Сотні ітерацій')
ax1.set_ylabel('Вартість')

ax2.scatter(y_test, y_pred_test, alpha=0.5)
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
ax2.set_title('Прогнозована міцність vs Фактична')
ax2.set_xlabel('Фактична міцність')
ax2.set_ylabel('Прогнозована міцність')
plt.show()

feature_names = df.columns[:-1]
plt.figure(figsize=(10, 5))
plt.bar(feature_names, abs(w_final))
plt.xticks(rotation=45)
plt.title('Важливість ознак (абсолютні значення ваг)')
plt.show()

alphas_to_test = [0.001, 0.01, 0.05]
plt.figure(figsize=(8, 5))

for test_alpha in alphas_to_test:
    _, _, J_hist_test = gradient_descent(X_train_norm, y_train, w_init, b_init, alpha=test_alpha, num_iters=500)
    plt.plot(J_hist_test, label=f'alpha = {test_alpha}')

plt.title('Експеримент 1. Вплив швидкості навчання на збіжність')
plt.xlabel('Ітерації')
plt.ylabel('Вартість (J)')
plt.legend()
plt.grid(True)
plt.show()

scaler_mm = MinMaxScaler()
X_train_mm = scaler_mm.fit_transform(X_train)

_, _, J_hist_std = gradient_descent(X_train_norm, y_train, w_init, b_init, alpha=0.01, num_iters=500)
_, _, J_hist_mm = gradient_descent(X_train_mm, y_train, w_init, b_init, alpha=0.1, num_iters=500)

plt.figure(figsize=(8, 5))
plt.plot(J_hist_std, label='StandardScaler (alpha=0.01)', color='blue')
plt.plot(J_hist_mm, label='MinMaxScaler (alpha=0.1)', color='orange')
plt.title('Експеримент 2. Вплив методів нормалізації')
plt.xlabel('Ітерації')
plt.ylabel('Вартість (J)')
plt.legend()
plt.grid(True)
plt.show()

top_features_idx = np.argsort(abs(w_final))[-4:]
X_train_reduced = X_train_norm[:, top_features_idx]

w_init_reduced = np.zeros(X_train_reduced.shape[1])

_, _, J_hist_reduced = gradient_descent(X_train_reduced, y_train, w_init_reduced, b_init, alpha=0.01, num_iters=500)

_, _, J_hist_full = gradient_descent(X_train_norm, y_train, w_init, b_init, alpha=0.01, num_iters=500)

plt.figure(figsize=(8, 5))
plt.plot(J_hist_full, label='Всі 8 ознак', color='blue', alpha=0.6, linewidth=3)
plt.plot(J_hist_reduced, label='Топ-4 ознаки', color='red', linestyle='--')
plt.title('Експеримент 3. Зменшення кількості ознак')
plt.xlabel('Ітерації')
plt.ylabel('Вартість (J)')
plt.legend()
plt.grid(True)
plt.show()