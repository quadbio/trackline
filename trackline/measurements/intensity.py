import trackline
import scanpy as sc
import pandas as pd
import anndata as ad
import numpy as np
from sklearn.preprocessing import StandardScaler


def ave_track_int_norm(all_traj, min_length=5):
    """
    Calculates average spot intensities over all frames for all tracks in a given file and normalized by the median value of the average spot intensities of each ROI.

    Inputs:
        all_traj: DataFrame containing intensities of every spot in a file.
        min_length: Minimum length of trajectory accepted.

    Return:
        DataFrame containing roi_id, track_id, and corresponding normalized average intensity values.
    """
    # Initialize an empty DataFrame to store processed results
    results = pd.DataFrame()

    grouped = all_traj.groupby("roi_id")

    # Iterate over each ROI
    for roi_id, roi_group in grouped:
        roi_processed_df = pd.DataFrame()

        # List to store average intensities of each track within the ROI
        average_intensities = []

        for track_id in roi_group["track_id"].unique():
            single_traj = (
                roi_group[roi_group["track_id"] == track_id]
                .copy()
                .sort_values(by="frame")
            )

            if len(single_traj) < min_length:
                continue

            # Calculate average intensity for the current track
            average_intensity = single_traj["mean_spot_intensity"].mean()
            average_intensities.append(average_intensity)

        # Calculate the median intensity from the average intensities of all tracks within the ROI
        median_intensity = np.median(average_intensities)

        # Iterate over each track again to calculate normalized intensity
        for track_id in roi_group["track_id"].unique():
            single_traj = (
                roi_group[roi_group["track_id"] == track_id]
                .copy()
                .sort_values(by="frame")
            )

            if len(single_traj) < min_length:
                continue

            # Calculate average intensity for the current track
            average_intensity = single_traj["mean_spot_intensity"].mean()

            # Normalize average intensity by the median intensity of the ROI
            normalized_intensity = average_intensity / median_intensity

            # Append processed results for the current track to the DataFrame for the current ROI
            roi_processed_df = pd.concat(
                [
                    roi_processed_df,
                    pd.DataFrame(
                        {
                            "roi_id": roi_id,
                            "track_id": track_id,
                            "ave_int_norm": normalized_intensity,
                        },
                        index=[0],
                    ),
                ]
            )

        # Append processed results for the current ROI to the final DataFrame
        results = pd.concat([results, roi_processed_df])

    return results


def cyto_int_norm(all_traj, min_length=5):
    """
    Calculates normalized actin and tubulin spot intensities over all tracks in a file
    for both average track values and individual spots.

    Inputs:
        all_traj: DataFrame containing spot intensities and track information.
        min_length: Minimum length of trajectory accepted.

    Returns:
        DataFrame with:
            - Normalized intensities as lists per track (act_int_norm_list, tub_int_norm_list)
            - Average normalized intensities per track (ave_act_int_norm, ave_tub_int_norm)
    """
    # Initialize list to store spot-level results
    spot_results = []

    # Iterate over each unique track
    for track_id in all_traj["track_id"].unique():
        single_traj = (
            all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
        )

        if len(single_traj) < min_length:
            continue

        # Add all spot-level intensities to spot-level results
        for _, row in single_traj.iterrows():
            spot_results.append(
                {
                    "track_id": track_id,
                    "frame": row["frame"],
                    "act_int": row["mean_actin_intensity"],
                    "tub_int": row["mean_tubulin_intensity"],
                    "cell_comp": row["cell_comp"],
                }
            )

    # Convert spot-level results to DataFrame
    spot_df = pd.DataFrame(spot_results)

    # Debugging: Print shape of spot_df
    # print(f"spot_df shape: {spot_df.shape}")

    # Normalize intensities with StandardScaler (only for spots)
    scaler = StandardScaler()
    spot_df[["act_int_norm", "tub_int_norm"]] = scaler.fit_transform(
        spot_df[["act_int", "tub_int"]]
    )

    # Now, create lists for each track_id containing the normalized intensities
    track_results = []

    # Group by track_id to collect all normalized intensities into lists
    for track_id, group in spot_df.groupby("track_id"):
        act_int_norm_list = group["act_int_norm"].tolist()
        tub_int_norm_list = group["tub_int_norm"].tolist()
        cell_comp_list = group["cell_comp"].tolist()

        ave_act_int_norm = group["act_int_norm"].mean()
        ave_tub_int_norm = group["tub_int_norm"].mean()

        track_results.append(
            {
                "track_id": track_id,
                "act_int_norm": act_int_norm_list,
                "tub_int_norm": tub_int_norm_list,
                "ave_act_int_norm": ave_act_int_norm,
                "ave_tub_int_norm": ave_tub_int_norm,
                "cell_comp": cell_comp_list,
            }
        )

    # Convert the track-level results to DataFrame
    track_level_df = pd.DataFrame(track_results)

    # Return the track-level DataFrame with both the lists and averages
    return track_level_df[
        [
            "track_id",
            "act_int_norm",
            "tub_int_norm",
            "ave_act_int_norm",
            "ave_tub_int_norm",
            "cell_comp",
        ]
    ]


def cyto_int_norm_whole_tracks(all_traj, min_length=5):
    """
    Calculates normalized actin and tubulin spot intensities over all tracks in a file
    for both average track values and individual spots.

    Inputs:
        all_traj: DataFrame containing spot intensities and track information.
        min_length: Minimum length of trajectory accepted.

    Returns:
        DataFrame with:
            - Normalized intensities (act_int_norm, tub_int_norm)
            - Average normalized intensities per track (ave_act_int_norm, ave_tub_int_norm)
    """
    # Initialize list to store track-level results
    track_results = []

    # Iterate over each unique track
    for track_id in all_traj["track_id"].unique():
        single_traj = (
            all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
        )

        if len(single_traj) < min_length:
            continue

        # Normalize intensities with StandardScaler (only for spots in the track)
        scaler = StandardScaler()
        single_traj[["act_int_norm", "tub_int_norm"]] = scaler.fit_transform(
            single_traj[["mean_actin_intensity", "mean_tubulin_intensity"]]
        )

        # Calculate average normalized intensities for this track
        ave_act_int_norm = single_traj["act_int_norm"].mean()
        ave_tub_int_norm = single_traj["tub_int_norm"].mean()

        # Add track-level results (no lists, just individual values)
        track_results.append(
            {
                "track_id": track_id,
                "act_int_norm": single_traj["act_int_norm"].values,
                "tub_int_norm": single_traj["tub_int_norm"].values,
                "ave_act_int_norm": ave_act_int_norm,
                "ave_tub_int_norm": ave_tub_int_norm,
            }
        )

    # Convert the track-level results to DataFrame
    track_level_df = pd.DataFrame(track_results)

    # Return the track-level DataFrame with both the individual intensities and averages
    return track_level_df[
        [
            "track_id",
            "act_int_norm",
            "tub_int_norm",
            "ave_act_int_norm",
            "ave_tub_int_norm",
        ]
    ]
