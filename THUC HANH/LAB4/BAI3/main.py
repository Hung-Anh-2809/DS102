import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from SoftMarginSVM_SGD import SoftMarginSVM_SGD

df = pd.read_csv(Path(__file__).resolve().parents[2] / "LAB1" / "BAI2" / "data" / "yugioh.csv")

# Chia tập theo tỉ lệ của các nhãn
def train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    unique_classes = np.unique(y)
    train_indices = np.array([], dtype=int)
    test_indices = np.array([], dtype=int)
    
    for c in unique_classes:
        c_indices = np.where(y == c)[0]
        np.random.shuffle(c_indices)
        
        n_test = int(len(c_indices) * test_size)
        
        test_indices = np.concatenate((test_indices, c_indices[:n_test]))
        train_indices = np.concatenate((train_indices, c_indices[n_test:]))
    
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]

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
    X, y, test_size=0.2, random_state=42
)

# Chuẩn hóa dữ liệu
train_mean = train_data.mean(axis=0)
train_std = train_data.std(axis=0)
train_std[train_std == 0] = 1.0
train_data = (train_data - train_mean) / train_std
test_data = (test_data - train_mean) / train_std

# Huấn luyện
model = SoftMarginSVM_SGD(C=1.0, epochs=100, learning_rate=0.0001)
model.fit(train_data, train_labels)

# Đánh giá
metrics = model.evaluate(test_data, test_labels)

print("Kết quả Bài toán 3 (Soft Margin SVM SGD - NumPy):")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

# Visualize loss function
plt.figure(figsize=(8, 5))
plt.plot(model.loss_history, color='blue', linewidth=2)
plt.title('Training Loss Function - Soft Margin SVM SGD - NumPy')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('softmarginsvm_sgd_numpy_loss_function.png', dpi=300, bbox_inches='tight')
plt.show()