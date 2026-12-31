import numpy as np

class NaiveBayes():
    def __init__(self, smoothing=1.0):
        # Initialize smoothing
        self.smoothing = smoothing

    def forward(self, X, y):
        # Fit model to binary features X and labels y
        self.priors = {}
        self.feature_probs = {}
        self.classes = np.unique(y)

        for label in self.classes:
            sample_classes = X[label == y]
            n_classes = len(sample_classes)

            self.priors[label] = n_classes / len(y)

            counts = np.sum(sample_classes, axis=0)
            self.feature_probs[label] = (counts + self.smoothing) / (n_classes + 2 * self.smoothing)


    def predict(self, X):
        # Predict class labels for test set X
        predictions = []

        for sample in X:
            scores = []
            for label in self.classes:
                prior = self.priors[label]
                feature_prob = np.where(sample == 1, self.feature_probs[label], 1 - self.feature_probs[label])

                score = np.log(prior) + np.sum(np.log(feature_prob))

                scores.append(score)
            prediction = self.classes[np.argmax(scores)]
            predictions.append(prediction)
        
        return np.array(predictions)
        