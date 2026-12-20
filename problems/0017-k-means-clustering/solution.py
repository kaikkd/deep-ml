def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    centroids = initial_centroids.copy()
    assert k == len(initial_centroids)
    assert k > 0
    for _ in range(max_iterations):

        # allocate points to group
        group = [[] for _ in range(k)]
        for point in points:
            prev_dis = float('inf')
            closet_idx = 0
            for i, centroid in enumerate(centroids):
                dis = sum((a - b) ** 2 for a, b in zip(point, centroid))
                if dis < prev_dis:
                    closet_idx = i
                    prev_dis = dis
            group[closet_idx].append(point)

        # update centroids
        new_centroids = []
        for i, group_points in enumerate(group):
            if not group_points:
                new_centroids.append(centroids[i])
                continue

            new_point = tuple(sum(dim) / len(group_points) for dim in zip(*group_points))
            new_centroids.append(new_point)
        if centroids == new_centroids:
            break
        centroids = new_centroids

    return centroids