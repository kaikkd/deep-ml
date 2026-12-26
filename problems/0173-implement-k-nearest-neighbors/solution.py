import numpy as np

def k_nearest_neighbors(points, query_point, k):
    """
    Find k nearest neighbors to a query point
    
    Args:
        points: List of tuples representing points [(x1, y1), (x2, y2), ...]
        query_point: Tuple representing query point (x, y)
        k: Number of nearest neighbors to return
    
    Returns:
        List of k nearest neighbor points as tuples
        When distances are tied, points appearing earlier in the input list come first.
    """
    distances = []
    query_point = np.array(query_point)
    for point in points:
        cur_point = np.array(point)
        dis = np.sum((query_point - cur_point) ** 2)
        distances.append((dis, point))
    
    distances.sort()
    return [point for _, point in distances[:k]]