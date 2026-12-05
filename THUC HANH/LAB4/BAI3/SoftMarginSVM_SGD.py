import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

class SoftMarginSVM_SGD:
    def __init__(self, C: float  = 1.0, learning_rate: float = 0.0001, epochs: int = 100):
        self.w = None
        self.b = None
        self.C = C
        self.lr = learning_rate
        self.epochs = epochs
        self.loss_history = []
        
    def loss_fn(self, y_hat: np.ndarray, y: np.ndarray):
        """Tính toán giá trị hàm mất mát

        Args:
            y_hat (np.ndarray): (N, )
            y (np.ndarray): (N, )

        Returns:
            float: Giá trị mất mát
        """
        y = np.where(y <= 0, -1, 1)
        hinge_loss = np.maximum(0.0, 1.0 - y * y_hat).sum()
        return 0.5 * np.dot(self.w, self.w) + self.C * hinge_loss
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Huấn luyện trọng số w và độ chệch b bằng thuật toán Stochastic Gradient Descent

        Args:
            X (np.ndarray): (N, D)
            y (np.ndarray): (N, )
        """
        
        N, D = X.shape
        
        y = np.where(y <= 0, -1, 1)
        
        self.w = np.zeros((D, ))
        self.b = 0.0
        self.loss_history = []
        
        for epoch in range(self.epochs):            
            for i in range(N):
                x_i = X[i]
                y_i = y[i]
                               
                grad_w = None
                grad_b = None
                                
                if y_i * (self.w @ x_i + self.b) >= 1:
                    grad_w = self.w / N
                    grad_b = 0.0
                else:
                    grad_w = (self.w / N) - self.C * y_i * x_i
                    grad_b = -self.C * y_i

                self.w = self.w - grad_w * self.lr
                self.b = self.b - grad_b * self.lr
                
            y_hat = X @ self.w + self.b
            loss = self.loss_fn(y_hat, y)
            self.loss_history.append(loss)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn nhị phân cho dữ liệu đầu vào

        Args:
            X (np.ndarray): (N, D)

        Returns:
            np.ndarray: (N, )
        """
        
        predicted_y = np.dot(X, self.w) + self.b
        return np.where(predicted_y <= 0, 0, 1)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray):
        """Đánh giá hiệu năng mô hình bằng Precision, Recall và F1-Score

        Args:
            X (np.ndarray): (N, D)
            y (np.ndarray): (N, )

        Returns:
            dict: Điểm của ba chỉ số
        """
        
        y_hat = self.predict(X)
              
        P = precision_score(y, y_hat)
        R = recall_score(y, y_hat)
        f1 = f1_score(y, y_hat)
        
        return {
            "Precision": P,
            "Recall": R,
            "F1 Score": f1
        }
