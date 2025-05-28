import trackline
import pandas as pd
import numpy as np
import skimage as ski
from sklearn.linear_model import LinearRegression
from scipy.spatial import distance


def calculate_mean_dist_nuc(all_traj: pd.DataFrame):
    """
    Calculates mean distance of a track to the nucleus by averaging over the distances of the single spots.

    Inputs:
        df containing coordinates and measured distances in um to nucleus of every trajectory of given input.

    Return:
        results: pd.DataFrame containing the mean distance to the nucleus of a given file.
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


def calculate_sliding_distance_to_origin_and_nucleus(
    df: pd.DataFrame, pixel_size: float, window_size: int, step_size: int
):
    """Calculates the distance to origin (center of first window) and distance to nucleus for all tracks using sliding windows.

    Inputs:
        df: DataFrame containing coordinates of all trajectories in an ROI, sorted by frame.
        pixel_size: Size of the pixel in one dimension in um.
        window_size: Size of the sliding window.
        step_size: Step size for sliding the window.

    Return:
        results: DataFrame containing track_id, window_id, sliding_dist_origin, and sliding_dist_nucleus for each window.
    """
    results_list = []

    # Iterate over each unique track_id
    for track_id in df["track_id"].unique():
        single_traj = df[df["track_id"] == track_id].copy().sort_values(by="frame")

        # Calculate the origin as the center of the first window
        first_window = single_traj.iloc[:window_size]
        first_center = np.mean(first_window[["x", "y"]].values * pixel_size, axis=0)

        window_id = 0

        # Loop over sliding windows
        for i in range(0, len(single_traj) - window_size + 1, step_size):
            window_traj = single_traj.iloc[i : i + window_size]  # Current window data

            # Calculate the center of the current window
            current_center = np.mean(
                window_traj[["x", "y"]].values * pixel_size, axis=0
            )

            # Calculate the Euclidean distance between current center and first window center
            dist_origin = distance.euclidean(current_center, first_center)

            # Calculate mean distance to nucleus for the current window
            dist_nucleus = window_traj["distance_nucleus"].mean()

            # Create a results DataFrame for the current track and window
            track_results = pd.DataFrame(
                {
                    "track_id": [track_id],
                    "window_id": [window_id],
                    "sliding_dist_origin": [dist_origin],
                    "sliding_dist_nucleus": [dist_nucleus],
                }
            )

            # Append the results to the main list
            results_list.append(track_results)

            window_id += 1

    # Concatenate all results into a single DataFrame
    results = pd.concat(results_list, ignore_index=True)

    return results


def calculate_mean_dist_edge(all_traj: pd.DataFrame):
    """
    Calculates mean distance of a track to the edge by averaging over the distances of the single spots.

    Inputs:
        df containing coordinates and measured distances in um to cell edge of every trajectory of given input.

    Return:
        results: pd.DataFrame containing the mean distance to the edge of a given file.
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

        ave_dist = single_traj["distance_edge"].mean()

        # Create DataFrame to store results
        df_tmp = pd.DataFrame({"track_id": [track_id], "mean_dist_edge": [ave_dist]})

        # Append results to output DataFrame
        results = pd.concat([results, df_tmp])
        results = results.drop_duplicates().reset_index(drop=True)
    return results


def calculate_delta_dist_edge(all_traj: pd.DataFrame):
    """
    Calculates the difference in distance to the edge of the cell by subtracting the first position's distance from the last position's distance for each track.

    Inputs:
        all_traj: pd.DataFrame containing coordinates and measured distances in um to nucleus of every trajectory of given input.

    Return:
        results: pd.DataFrame containing the distance difference to the edge for each track.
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
        first_dist = single_traj["distance_edge"].iloc[0]
        last_dist = single_traj["distance_edge"].iloc[-1]
        delta_dist_nuc = last_dist - first_dist

        # Create DataFrame to store results
        df_tmp = pd.DataFrame(
            {"track_id": [track_id], "dist_diff_edge": [delta_dist_nuc]}
        )

        # Append results to output DataFrame
        results = pd.concat([results, df_tmp])

    # Reset index of the results DataFrame
    results = results.drop_duplicates().reset_index(drop=True)

    return results
