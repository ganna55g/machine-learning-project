
import html
import re

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


URL_RE = re.compile(r"(?:https?://|www\.)[^\s\"'<>]+")
TAG_RE = re.compile(r"<[^>]*>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text):
    """
    Clean text by:
    1. Removing HTML entities.
    2. Converting text to lowercase.
    3. Replacing URLs.
    4. Removing HTML tags.
    5. Removing numbers and punctuation.
    6. Removing English stopwords.
    """
    text = html.unescape(str(text)).lower()
    text = URL_RE.sub(" url ", text)
    text = TAG_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)

    return " ".join(
        word for word in text.split()
        if word not in ENGLISH_STOP_WORDS
    )


class ScratchLogReg(BaseEstimator, ClassifierMixin):

    def __init__(self, lr=1.0, n_iter=500, l2=1e-3):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2

    def fit(self, X, y):
        y = np.asarray(y)

        self.classes_ = np.unique(y)

        if len(self.classes_) != 2:
            raise ValueError(
                "ScratchLogReg requires exactly two classes."
            )

        t = (y == self.classes_[1]).astype(float)

        n, d = X.shape

        self.w_ = np.zeros(d)
        self.b_ = 0.0
        self.loss_ = []

        for _ in range(self.n_iter):

            p = expit(X @ self.w_ + self.b_)

            error = p - t

            grad_w = np.asarray(X.T @ error).ravel() / n
            grad_w += self.l2 * self.w_

            grad_b = np.mean(error)

            self.w_ -= self.lr * grad_w
            self.b_ -= self.lr * grad_b

            eps = 1e-12

            loss = -np.mean(
                t * np.log(p + eps)
                + (1 - t) * np.log(1 - p + eps)
            )

            self.loss_.append(loss)

        return self

    def decision_function(self, X):
        return X @ self.w_ + self.b_

    def predict_proba(self, X):
        p1 = expit(self.decision_function(X))

        return np.column_stack([
            1 - p1,
            p1
        ])

    def predict(self, X):
        predictions = (
            self.decision_function(X) > 0
        ).astype(int)

        return self.classes_[predictions]
