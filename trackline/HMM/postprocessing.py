import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression

from tqdm import tqdm

# Function updated with distance to nucleus and distance to origin
def calculate_tracklet_metrics(
    all_traj: pd.DataFrame,
    deltat: float,
    pixel_size: float = 0.134,
    min_length: int = 3,
    percent_points: float = 0.2,
    min_points: int = 1,
):
    """
    Computes directionality, alpha from TAMSD, instantaneous diffusion coefficient, distance to origin,
    and distance to nucleus for all tracklets.

    Inputs:
        all_traj: DataFrame containing tracklet coordinates sorted by 'window_id'.
        deltat: Time interval between frames in seconds (for diffusion coefficient).
        pixel_size: Size of the pixel in micrometers (for diffusion coefficient).
        min_length: Minimum length of tracklet required for directionality and alpha calculation.
        percent_points: Percentage of points used for alpha fitting.
        min_points: Minimum points required to compute TAMSD.
        window_size: Size of the sliding window for distance calculations.
        step_size: Step size of the sliding window.

    Returns:
        pd.DataFrame with 'unique_tracklet_id_final', 'directionality_final_tracklet',
        'alpha_final_tracklet', 'inst_diff_coeff_tracklet', 'dist_origin_final_tracklet',
        'dist_nucleus_final_tracklet'.
    """
    results = []
    unique_tracklets = all_traj["unique_tracklet_id_final"].unique()

    for tracklet_id in tqdm(
        unique_tracklets, desc="Calculating tracklet metrics", unit="tracklet"
    ):
        single_traj = (
            all_traj[all_traj["unique_tracklet_id_final"] == tracklet_id]
            .copy()
            .sort_values(by="window_id")
        )

        # Directionality
        if len(single_traj) >= min_length:
            start_point = single_traj.iloc[0][["x", "y"]].to_numpy()
            end_point = single_traj.iloc[-1][["x", "y"]].to_numpy()
            euclidean_distance = np.linalg.norm(end_point - start_point)
            deltas = np.linalg.norm(
                np.diff(single_traj[["x", "y"]].values, axis=0), axis=1
            )
            total_path_length = deltas.sum()
            directionality = (
                euclidean_distance / total_path_length
                if total_path_length != 0
                else np.nan
            )
        else:
            directionality = np.nan

        # Alpha from TAMSD
        alpha = np.nan
        if len(single_traj) >= min_length:
            tvalues = (
                single_traj["window_id"].values[:, None]
                - single_traj["window_id"].values
            )
            lags = np.arange(len(single_traj)) + 1
            final_lags, tamsd = [], []

            for lag in lags:
                x, y = np.where(tvalues == lag)
                if len(x) < min_points:
                    continue
                tmp_tamsd = np.mean(
                    np.square(
                        single_traj.iloc[x][["x", "y"]].values
                        - single_traj.iloc[y][["x", "y"]].values
                    )
                )
                final_lags.append(lag)
                tamsd.append(tmp_tamsd)

            if len(final_lags) >= min_length:
                df_tmp = pd.DataFrame({"lags": final_lags, "tamsd": tamsd})
                x = np.log10(df_tmp["lags"])
                y = np.log10(df_tmp["tamsd"])
                num_points = max(min_length, int(len(df_tmp) * percent_points))
                model = LinearRegression()
                model.fit(
                    x.to_numpy().reshape(-1, 1)[:num_points], y.to_numpy()[:num_points]
                )
                alpha = model.coef_[0].round(4)

        # Instantaneous Diffusion Coefficient
        if len(single_traj) >= 2:
            displacement_x_um = (
                single_traj["x"] - single_traj["x"].shift(1)
            ) * pixel_size
            displacement_y_um = (
                single_traj["y"] - single_traj["y"].shift(1)
            ) * pixel_size
            squared_diff_in_um = np.square(displacement_x_um) + np.square(
                displacement_y_um
            )
            inst_diff_coeff = squared_diff_in_um.mean() / (4 * deltat)
        else:
            inst_diff_coeff = np.nan

        # Calculate distance to origin (absolute distance between first and last window)
        first_window = single_traj.iloc[0][["x", "y"]].to_numpy()
        last_window = single_traj.iloc[-1][["x", "y"]].to_numpy()
        dist_origin = np.abs(np.linalg.norm(last_window - first_window))

        # Calculate distance to nucleus (delta between first and last window of sliding_dist_nucleus)
        dist_nucleus = (
            single_traj["sliding_dist_nucleus"].iloc[-1]
            - single_traj["sliding_dist_nucleus"].iloc[0]
        )

        results.append(
            (
                tracklet_id,
                directionality,
                alpha,
                inst_diff_coeff,
                dist_origin,
                dist_nucleus,
            )
        )

    # Creating the final DataFrame to return
    tracklet_metrics_df = pd.DataFrame(
        results,
        columns=[
            "unique_tracklet_id_final",
            "directionality_final_tracklet",
            "alpha_final_tracklet",
            "inst_diff_coeff_final_tracklet",
            "dist_origin_final_tracklet",
            "dist_nucleus_final_tracklet",
        ],
    )

    return tracklet_metrics_df


# Orders the states by average alpha of the state so that the state increases with increasing alpha
def reorder_center_states_by_alpha(
    tracks, state_col="center_state_clean", alpha_col="alpha_final_tracklet"
):
    """
    Reorders center states based on the mean of a given alpha column.

    Parameters
    ----------
    tracks : pd.DataFrame
        DataFrame containing tracklet data with center state and alpha values.

    Returns
    -------
    pd.DataFrame
        A copy of the input DataFrame with an additional column 'center_state_ordered'
        where states are relabeled from 0 to N-1 in order of increasing mean alpha.
    """
    tracks = tracks.copy()

    # Compute average alpha per state and sort by average alpha
    state_alpha_means = tracks.groupby(state_col)[alpha_col].mean()
    ordered_states = state_alpha_means.sort_values().index.tolist()

    # Mapping
    state_mapping = {
        original_state: new_state
        for new_state, original_state in enumerate(ordered_states)
    }
    tracks["center_state_ordered"] = tracks[state_col].map(state_mapping).astype(int)

    return tracks
