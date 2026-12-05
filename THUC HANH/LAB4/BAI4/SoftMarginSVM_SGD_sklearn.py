import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv(Path(__file__).resolve().parents[2] / "LAB1" / "BAI2" / "data" / "yugioh.csv")

# Chỉ lọc các dòng là Quái thú (card_category == 0)
df_monster = df[df['card_category'] == 0].copy()

features = [
    'atk', 'def', 'level_rank',
    'price_cardmarket_eur', 'price_tcgplayer_usd', 'scale',
    'is_pendulum', 'is_fusion', 'is_synchro', 'is_xyz', 'is_link', 'is_ritual'
]

X = df_monster[features].fillna(-1).values

# Phân loại có phải là Effect Monster hay không
y = df_monster['is_effect'].values

# Chia tập Train / Test
train_data, test_data, train_labels, test_labels = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Chuẩn hóa dữ liệu
train_mean = train_data.mean(axis=0)
train_std = train_data.std(axis=0)
train_std[train_std == 0] = 1.0
train_data = (train_data - train_mean) / train_std
test_data = (test_data - train_mean) / train_std

# Huấn luyện
model = LinearSVC(C=1.0, random_state=42, max_iter=1000)
model.fit(train_data, train_labels)

# Đánh giá
y_predicted = model.predict(test_data)

P = precision_score(test_labels, y_predicted)
R = recall_score(test_labels, y_predicted)
f1 = f1_score(test_labels, y_predicted)

print("Kết quả Bài toán 3 (Soft Margin SVM SGD - Scikit Learn):")
print(f"Precision: {P:.4f}")
print(f"Recall: {R:.4f}")
print(f"F1 Score: {f1:.4f}")