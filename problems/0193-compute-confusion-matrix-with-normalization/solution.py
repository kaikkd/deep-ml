import numpy as np

def compute_confusion_matrix(y_true, y_pred, num_classes, normalize=None, round_decimals=4):

    confusion_matrix = [[0] * num_classes for _ in range(num_classes)]

    for y_t, y_p in zip(y_true, y_pred):
        confusion_matrix[y_t][y_p] += 1

    confusion_matrix = np.array(confusion_matrix).astype(float)

    if normalize == 'true':
        for r in range(num_classes):
            row_sum = np.sum(confusion_matrix[r])
            for c in range(num_classes):
                confusion_matrix[r][c] = np.round(confusion_matrix[r][c] / row_sum if row_sum else 0, round_decimals)
    elif normalize == 'pred':
        temp_matrix = confusion_matrix.T
        for r in range(num_classes):
            row_sum = np.sum(temp_matrix[r])
            for c in range(num_classes):
                temp_matrix[r][c] = np.round(temp_matrix[r][c] / row_sum if row_sum else 0, round_decimals)
        confusion_matrix = temp_matrix.T
    elif normalize == 'all':
        all_sum = np.sum(confusion_matrix)
        for r in range(num_classes):
            for c in range(num_classes):
                confusion_matrix[r][c] = np.round(confusion_matrix[r][c] / all_sum if all_sum else 0, round_decimals)

    return confusion_matrix.tolist()
    """
    Compute a KxK confusion matrix with optional normalization.

    Args:
        y_true: Iterable of true labels in [0, K-1]
        y_pred: Iterable of predicted labels in [0, K-1]
        num_classes: K, number of classes
        normalize: None | 'true' | 'pred' | 'all'
        round_decimals: decimals to round when normalization is applied

    Returns:
        list[list[int|float]] confusion matrix
    """
    # Your implementation here
