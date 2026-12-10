import numpy as np


def sphere_coordinates(center, radius, shape):
    """Return the coordinates of a sphere in a 3D array."""
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]

    distance = np.sqrt(
        (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2
    )

    return distance <= radius


def make_sample_data():
    """Generate a 3D RGB image with random spheres and a corresponding points layer."""

    n_points = 100

    points_centroids = np.random.rand(n_points, 3) * 100

    points_colors = np.random.rand(n_points, 3)
    points_colors /= np.sum(points_colors, axis=1)[:, np.newaxis]

    cell_types = np.random.choice([1, 2, 3], size=n_points)

    image = np.zeros((100, 100, 100, 3), dtype=np.uint8)

    for i in range(len(points_centroids)):
        sphere = sphere_coordinates(
            points_centroids[i],
            radius=cell_types[i] * 2,
            shape=image.shape[:3],
        )

        image[sphere] = (points_colors[i] * 255).astype(np.uint8)

    image_layer = (image, {'name': 'sample_image', 'rgb': True}, 'image')

    point_features = {
        'class': cell_types,
        'probability': np.random.rand(n_points),
    }

    # Convert (x, y, z) to napari's (z, y, x)
    points_layer = (
        points_centroids[:, ::-1],
        {
            'name': 'sample_points',
            'features': point_features,
            'size': 5,
        },
        'points',
    )

    return [image_layer, points_layer]
