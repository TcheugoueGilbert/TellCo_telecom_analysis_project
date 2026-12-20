"""
Regression models for satisfaction prediction.
"""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


class RegressionModel:
    def __init__(self, model_type="random_forest"):
        if model_type == "linear":
            self.model = LinearRegression()
        else:
            self.model = RandomForestRegressor()

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)
