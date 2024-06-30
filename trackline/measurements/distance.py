import trackline
import pandas as pd
import numpy as np
import skimage as ski
from sklearn.linear_model import LinearRegression


def calculate_mean_dist_nuc(all_traj: pd.DataFrame):
    """
    Calculates mean distance of a track to the nucleus by averaging over the distances of the single spots..

    Inputs:
        df containing coordinates and measured distances in um to nucleus of every trajectory of given input.

    Return:
        results: pd.DataFrame containing all instantaneous diffusion coefficients of a given file.
    """

    # Output results
    results = pd.DataFrame()

    # Loop for all tracks
    for track_id in all_traj["track_id"].unique():

        # Extract single trajectories and sort by frame
        single_traj = (
            all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
        )

        # Calculate average distance of each track to nucleus

        ave_dist = single_traj["distance_nucleus"].mean()

        # Create DataFrame to store results
        df_tmp = pd.DataFrame({"track_id": [track_id], "mean_dist_nuc": [ave_dist]})

        # Append results to output DataFrame
        results = pd.concat([results, df_tmp])
        results = results.drop_duplicates().reset_index(drop=True)
    return results


def calculate_delta_dist_nuc(all_traj: pd.DataFrame):
    """
    Calculates the difference in distance to the nucleus by subtracting the first position's distance from the last position's distance for each track.

    Inputs:
        all_traj: pd.DataFrame containing coordinates and measured distances in um to nucleus of every trajectory of given input.

    Return:
        results: pd.DataFrame containing the distance difference to the nucleus for each track.
    """

    # Output results
    results = pd.DataFrame()

    # Loop for all tracks
    for track_id in all_traj["track_id"].unique():

        # Extract single trajectories and sort by frame
        single_traj = (
            all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
        )

        # Calculate difference in distance to nucleus from first to last position
        first_dist = single_traj["distance_nucleus"].iloc[0]
        last_dist = single_traj["distance_nucleus"].iloc[-1]
        delta_dist_nuc = last_dist - first_dist

        # Create DataFrame to store results
        df_tmp = pd.DataFrame(
            {"track_id": [track_id], "dist_diff_nuc": [delta_dist_nuc]}
        )

        # Append results to output DataFrame
        results = pd.concat([results, df_tmp])

    # Reset index of the results DataFrame
    results = results.drop_duplicates().reset_index(drop=True)

    return results
