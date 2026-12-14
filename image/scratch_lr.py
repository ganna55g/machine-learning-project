import numpy as np

class MyLogisticRegression:
    def __init__(self, lr=0.1, epochs=300, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        self.W = np.zeros((n_features, n_classes))
        self.b = np.zeros(n_classes)
        Y = np.eye(n_classes)[y]
        for _ in range(self.epochs):
            probs = self.predict_proba(X)
            error = probs - Y
            self.W -= self.lr * ((X.T @ error) / n_samples + self.l2 * self.W)
            self.b -= self.lr * error.mean(axis=0)

    def predict_proba(self, X):
        scores = X @ self.W + self.b
        scores = scores - scores.max(axis=1, keepdims=True)
        e = np.exp(scores)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
