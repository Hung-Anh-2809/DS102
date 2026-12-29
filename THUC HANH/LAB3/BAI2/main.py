import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from BAI1.linear_regression import LinearRegression

df = pd.read_csv(Path(__file__).resolve().parents[2] / "LAB1" / "BAI2" / "data" / "yugioh.csv")

# Chia tập theo tỉ lệ
def train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    indices = np.random.permutation(len(X))
    n_test = int(len(X) * test_size)
    
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

# Chỉ lọc các dòng là Quái thú (card_category == 0) và có chỉ số ATK hợp lệ (>= 0)
df_monster = df[(df['card_category'] == 0) & (df['atk'].notna()) & (df['atk'] >= 0)].copy()

features = [
    'def', 'level_rank', 'linkval', 'scale', 'link_marker_count',
    'price_cardmarket_eur', 'price_tcgplayer_usd', 'is_extra_deck',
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
metrics = model.evaluate(X_test, y_test)

print("Kết quả Bài toán 2 (Linear Regression - NumPy - Dữ liệu chuẩn hoá):")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")