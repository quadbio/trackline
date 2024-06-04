import trackline
from scipy.linalg import block_diag
from sklearn.metrics.pairwise import euclidean_distances
import scanpy as sc
import pandas as pd
import anndata as ad
import numpy as np
import skimage as ski


def neighbor_measurements(
    tracking_data: pd.DataFrame,
    n_neighbors: int = 5,
    max_dist: float = 50.0,
) -> pd.DataFrame:
    """Calculates the neighborhood measurements along tracks.

    Parameters
    ----------
    tracking_data: pd.DataFrame
        The input dataframe containing the x and y coordinates of the tracked objects.
    n_neighbors: int
        The number of neighbors used for measuring the nearest neighbor distances.
    max_dist : float
        The maximum distance used for counting n-nearest neighbors

    Returns
    -------
    measurements : pd.DataFrame
    """
    # Calculate spot-spot distance matrix for all spots in a movie
    tracking_data = tracking_data.sort_values(["roi_id", "frame"])
    coords = np.array(tracking_data[["x", "y"]])
    distance_matrix = euclidean_distances(coords, coords)
    # Remove any connections between rois
    unique_rois = tracking_data["roi_id"].value_counts().sort_index(ascending=True)
    block_rois = block_diag(*[np.ones((x, x)) for x in unique_rois])

    # Remove any connections between timepoints
    unique_frames = []
    for roi in unique_rois.index:
        tracking_roi = tracking_data[tracking_data["roi_id"] == roi]
        unique_frame = tracking_roi["frame"].value_counts().sort_index(ascending=True)
        unique_frames += [np.ones((x, x)) for x in unique_frame]
    block_frames = block_diag(*unique_frames)

    # Multiple matrix with block diagonal matrices to remove connections
    distance_matrix = distance_matrix * block_frames * block_rois
    # Calculate metrics
    # Mean distance to n neighbors
    mean_dist = []
    for dist_mat in distance_matrix:
        neigh_dist = np.mean(sorted(dist_mat[np.nonzero(dist_mat)])[:n_neighbors])
        mean_dist.append(neigh_dist)
    tracking_data["distance_neighbors"] = mean_dist
    # Distance to N neighbors
    tracking_data["n_neighbors"] = np.count_nonzero(
        distance_matrix * (distance_matrix < max_dist), axis=0
    )
    tracking_data_mean = (
        tracking_data.groupby("track_id", sort=False)
        .mean()[["distance_neighbors", "n_neighbors"]]
        .add_suffix("_mean")
    )
    tracking_data_first = tracking_data.groupby(["track_id"], sort=False).first()
    tracking_data_last = tracking_data.groupby(["track_id"], sort=False).last()
    tracking_data_mean["delta_distance_neighbors"] = (
        tracking_data_last["distance_neighbors"]
        - tracking_data_first["distance_neighbors"]
    )
    tracking_data_mean["delta_n_neighbors"] = (
        tracking_data_last["n_neighbors"] - tracking_data_first["n_neighbors"]
    )
    return tracking_data_mean
