import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class LinearRegression:
    def __init__(self):
        self.w = None
        self.b = 0.0
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Tính toán trọng số w và độ chệch b

        Args:
            X (np.ndarray): (N, D)
            y (np.ndarray): (N, )
        """
        
        N, D = X.shape
        
        X_new = np.ones((N, D + 1), dtype=X.dtype)        
        X_new[:, 1:] = X
        
        theta = np.linalg.pinv(X_new) @ y
        
        self.b = theta[0]
        self.w = theta[1:]

    def predict(self, X: np.ndarray):
        """Dự đoán giá trị cho dữ liệu đầu vào

        Args:
            X (np.ndarray): (N, D)

        Returns:
            np.ndarray: (N, )
        """
        
        return X @ self.w + self.b
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Đánh giá hiệu năng mô hình bằng MSE, MAE và R2-Score

        Args:
            X (np.ndarray): (N, D)
            y (np.ndarray): (N, )

        Returns:
            dict
        """
        
        y_hat = self.predict(X)
        
        mse = mean_squared_error(y, y_hat)
        mae = mean_absolute_error(y, y_hat)
        r2 = r2_score(y, y_hat)
        
        return {
            "MSE": mse,
            "MAE": mae,
            "R2 Score": r2
        }
