"""ChurnModel class from the UML class diagram: wraps check_subscriber(), a scikit-learn
estimator and a decision threshold behind a small public interface."""
from .rules import check_subscriber
from .evaluation import evaluate


class ChurnModel:
    def __init__(self, estimator, threshold=0.5):
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.__model = estimator          # private: staff never touch the estimator directly
        self.__threshold = threshold

    @property
    def threshold(self):
        return self.__threshold

    @threshold.setter
    def threshold(self, value):
        if not 0.0 < value < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.__threshold = value

    @staticmethod
    def check_subscriber(call_drops, tenure_months, complaints):
        return check_subscriber(call_drops, tenure_months, complaints)

    def fit(self, X, y):
        self.__model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.__model.predict_proba(X)[:, 1]

    def predict(self, X):
        """Returns 1 (Churn) / 0 (Stay) using the chosen threshold."""
        return (self.predict_proba(X) >= self.__threshold).astype(int)

    @staticmethod
    def evaluate(y_true, y_pred):
        lab = lambda v: ["C" if int(x) else "S" for x in v]
        return evaluate(lab(y_true), lab(y_pred))
