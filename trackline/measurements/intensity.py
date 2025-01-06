import trackline
import scanpy as sc
import pandas as pd
import anndata as ad
import numpy as np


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
