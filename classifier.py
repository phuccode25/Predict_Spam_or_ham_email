from sklearn.linear_model import LogisticRegression

class SpamClassifier:
    def __init__(self):
        self.model = LogisticRegression()

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_one(self, vector):
        return self.model.predict(vector)[0]
