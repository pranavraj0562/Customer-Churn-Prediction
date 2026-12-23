
import numpy as np


class RegressionTree:

    def __init__(self, max_depth=3, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_loss = float("inf")
        best_split = None

        for feature in range(n_features):
            thresholds = np.unique(
                np.percentile(
                    X[:, feature],
                    [10, 20, 30, 40, 50, 60, 70, 80, 90]
                )
            )

            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if left_mask.sum() < 2 or right_mask.sum() < 2:
                    continue

                left_y = y[left_mask]
                right_y = y[right_mask]

                loss = (
                    np.sum((left_y - left_y.mean()) ** 2)
                    + np.sum((right_y - right_y.mean()) ** 2)
                )

                if loss < best_loss:
                    best_loss = loss
                    best_split = (feature, threshold)

        return best_split

    def _build_tree(self, X, y, depth):
        prediction = float(np.mean(y))

        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or np.all(y == y[0])
        ):
            return prediction

        split = self._best_split(X, y)

        if split is None:
            return prediction

        feature, threshold = split
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        if not left_mask.any() or not right_mask.any():
            return prediction

        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self._build_tree(X[right_mask], y[right_mask], depth + 1)
        }

    def fit(self, X, y):
        self.tree = self._build_tree(X, y, 0)
        return self

    def _predict_one(self, x, node):
        if not isinstance(node, dict):
            return node

        if x[node["feature"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])

        return self._predict_one(x, node["right"])

    def predict(self, X):
        return np.array([
            self._predict_one(x, self.tree) for x in X
        ])


class CustomGradientBoosting:

    def __init__(
        self,
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.initial_prediction = None
        self.trees = []

    def _sigmoid(self, x):
        x = np.clip(x, -30, 30)
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)

        positive_rate = np.clip(
            np.mean(y), 1e-8, 1 - 1e-8
        )

        self.initial_prediction = np.log(
            positive_rate / (1 - positive_rate)
        )

        raw_predictions = np.full(
            len(y), self.initial_prediction
        )

        self.trees = []

        for iteration in range(self.n_estimators):
            probabilities = self._sigmoid(raw_predictions)
            residuals = y - probabilities

            tree = RegressionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)

            tree_predictions = tree.predict(X)

            raw_predictions += (
                self.learning_rate * tree_predictions
            )

            self.trees.append(tree)

        return self

    def predict_proba(self, X):
        raw_predictions = np.full(
            len(X), self.initial_prediction
        )

        for tree in self.trees:
            raw_predictions += (
                self.learning_rate * tree.predict(X)
            )

        probabilities = self._sigmoid(raw_predictions)

        return np.column_stack([
            1 - probabilities,
            probabilities
        ])

    def predict(self, X, threshold=0.3):
        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= threshold).astype(int)
