import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv(Path(__file__).resolve().parents[2] / "LAB1" / "BAI2" / "data" / "yugioh.csv")

# Chỉ lọc các dòng là Quái thú (card_category == 0) và có chỉ số ATK hợp lệ (>= 0)
df_monster = df[(df['card_category'] == 0) & (df['atk'].notna()) & (df['atk'] >= 0)].copy()

features = [
    'def', 'level_rank', 'linkval', 'scale',
    'price_cardmarket_eur', 'price_tcgplayer_usd',
    'is_pendulum', 'is_fusion', 'is_ritual', 'is_synchro', 'is_xyz',
    'is_link', 'is_effect', 'is_normal'
]

X = df_monster[features].fillna(0).values
y = df_monster['atk'].values

# Chia tập Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Chuẩn hóa dữ liệu
train_mean = X_train.mean(axis=0)
train_std = X_train.std(axis=0)
train_std[train_std == 0] = 1.0
X_train = (X_train - train_mean) / train_std
X_test = (X_test - train_mean) / train_std

# Huấn luyện
model = LinearRegression()
model.fit(X_train, y_train)

# Đánh giá
y_predicted = model.predict(X_test)

mse = mean_squared_error(y_test, y_predicted)
mae = mean_absolute_error(y_test, y_predicted)
r2 = r2_score(y_test, y_predicted)

print("Kết quả Bài toán 4 (Linear Regression - Scikit Learn):")
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R2 Score: {r2:.4f}")
