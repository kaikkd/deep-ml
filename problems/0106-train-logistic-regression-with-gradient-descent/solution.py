import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    
    bias_column = np.ones(X.shape[0])
    X = np.column_stack((bias_column, X))
    losses = []
    theta = np.zeros(X.shape[1])

    for _ in range(iterations):
        z = X @ theta

        # sigmod z to p
        p = 1 / (1 + np.exp(-z))

        loss = -sum(np.log(p) * y + np.log(1 - p) * (1 - y))
        losses.append(round(float(loss), 4))

        gradients = X.T @ (p - y)

        theta -= learning_rate * gradients
    
    return (np.round(theta, 4).tolist(), losses)
