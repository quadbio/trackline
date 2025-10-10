import trackline
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.spatial import distance


def calculate_inst_diff_coeff(all_traj: pd.DataFrame, deltat: float, pixel_size: float):
    """
    Calculates instanteneous diffusion coefficient of all tracks in a given file.

    Inputs:
        df containing coordintes of every trajectory of given input.
        deltat: time interval between frames in seconds.
        pixel_size: Size of the pixel in one dimension in um.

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

        # Calculate diffusion coefficient for single trajectory

        # Extract x and y values
        x_values = single_traj.loc[:, "x"]
        y_values = single_traj.loc[:, "y"]

        # Calculate the displacement between current and previous positions and convert from pixels to micrometers
        displacement_x_um = (x_values - x_values.shift(1)) * pixel_size
        displacement_y_um = (y_values - y_values.shift(1)) * pixel_size

        # Calculate the squared difference in micrometers
        squared_diff_in_um = np.square(displacement_x_um) + np.square(displacement_y_um)

        # Calculate the mean diffusion coefficient D
        diff = squared_diff_in_um.mean() / (4 * deltat)

        # Create DataFrame to store results
        df_tmp = pd.DataFrame({"track_id": [track_id], "inst_diff_coeff": [diff]})

        # Append results to output DataFrame
        results = pd.concat([results, df_tmp])
        results = results.drop_duplicates().reset_index(drop=True)

    return results


def calculate_alpha_from_tamsd(
    all_traj: pd.DataFrame, min_points: int = 1, min_length: int = 5, percent_points=0.2
):
    """Calculates the anomalous exponent alpha from MSD calculations for all tracks in a given ROI.

    Inputs:
        all_traj: DataFrame containing coordinates of every trajectory in an ROI, sorted by "frame".
        min_points: Minimum number of points to consider time-averaged MSD.
        min_length: Minimum length of trajectory accepted.
        percent_points: Percentage of points to consider for fitting the slope.

    Return:
        DataFrame containing track_id and corresponding alpha values.
    """
    # Function to calculate slope of fitted curve to tamsd values in log-log space. The function uses the first 20% of the track or a min of 5 points.
    def get_alpha_20(traj):
        num_points = max(min_length, int(traj.shape[0] * percent_points))
        if traj.shape[0] < min_length:
            return np.nan
        model = LinearRegression()
        x = np.log10(traj.loc[:, "lags"])
        y = np.log10(traj.loc[:, "tamsd"])
        model.fit(x.to_numpy().reshape(-1, 1)[:num_points], y.to_numpy()[:num_points])
        return model.coef_.round(4)[0]

    # Calculate time-averaged MSD for all tracks
    results = pd.DataFrame()
    for track_id in all_traj["track_id"].unique():
        single_traj = (
            all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
        )
        if len(single_traj) < min_length:
            continue

        # Calculate time-averaged MSD for a single track
        tvalues = single_traj["frame"].values
        tvalues = tvalues[:, None] - tvalues
        lags = np.arange(len(single_traj)) + 1

        final_lags = []
        tamsd = []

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

        df_tmp = pd.DataFrame({"lags": final_lags, "tamsd": tamsd})
        df_tmp["track_id"] = track_id
        results = pd.concat([results, df_tmp])

    # Calculate alpha for each track
    alpha_values = []
    for track_id in results["track_id"].unique():
        traj = results[results["track_id"] == track_id]
        alpha = get_alpha_20(traj)
        alpha_values.append((track_id, alpha))

    return pd.DataFrame(alpha_values, columns=["track_id", "alpha"])


def calculate_alpha_from_tamsd_plus_single_tamsd(
    all_traj: pd.DataFrame,
    pixel_size: float,
    deltat: float,
    min_points: int = 1,
    min_length: int = 5,
    percent_points=0.2,
):
    """Calculates the anomalous exponent alpha from MSD calculations for all tracks in a given ROI.

    Inputs:
        all_traj: DataFrame containing coordinates of every trajectory in an ROI, sorted by "frame".
        pixel_size: Size of a pixel in micrometers.
        deltat: Time interval between frames in seconds.
        min_points: Minimum number of points to consider time-averaged MSD.
        min_length: Minimum length of trajectory accepted.
        percent_points: Percentage of points to consider for fitting the slope.

    Return:
        DataFrame containing track_id, alpha values, and MSD of the first lag.
    """
    # Function to calculate slope of fitted curve to tamsd values in log-log space. The function uses the first 20% of the track or a min of 5 points.
    def get_alpha_20(traj):
        num_points = max(min_length, int(traj.shape[0] * percent_points))
        if traj.shape[0] < min_length:
            return np.nan
        model = LinearRegression()
        x = np.log10(traj.loc[:, "lags"])
        y = np.log10(traj.loc[:, "tamsd"])
        model.fit(x.to_numpy().reshape(-1, 1)[:num_points], y.to_numpy()[:num_points])
        return model.coef_.round(4)[0]

    # Calculate time-averaged MSD for all tracks
    results = pd.DataFrame()
    for track_id in all_traj["track_id"].unique():
        single_traj = (
            all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
        )
        if len(single_traj) < min_length:
            continue

        # Calculate time-averaged MSD for a single track
        tvalues = single_traj["frame"].values
        tvalues = tvalues[:, None] - tvalues
        lags = np.arange(len(single_traj)) + 1

        final_lags = []
        tamsd = []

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

        df_tmp = pd.DataFrame({"lags": final_lags, "tamsd": tamsd})
        df_tmp["track_id"] = track_id
        results = pd.concat([results, df_tmp])

    # Calculate alpha and first lag MSD for each track
    output = []
    for track_id in results["track_id"].unique():
        traj = results[results["track_id"] == track_id]
        alpha = get_alpha_20(traj)
        if not traj.empty:
            first_lag_msd = (
                traj["tamsd"].iloc[0] * (pixel_size**2) / deltat
            )  # Convert first lag MSD to micrometers^2/sec
        else:
            first_lag_msd = np.nan
        output.append((track_id, alpha, first_lag_msd))

    return pd.DataFrame(output, columns=["track_id", "alpha", "first_lag_msd"])


def calculate_directionality(all_traj: pd.DataFrame, min_length: int = 5):
    """Function adapted from Guillaume Jacquemet. (2023) CellTracksColab
    A platform for compiling, analyzing, and exploring tracking data.
    bioRxiv. https://doi.org/10.1101/2023.10.20.563252

    Calculates directionality for all tracks in a given file.

    Inputs:
        all_traj: DataFrame containing coordinates of every trajectory in a file.
        min_length: Minimum length of trajectory accepted.

    Return:
        DataFrame containing track_id and corresponding directionality values.
    """
    # Calculate directionality for all tracks

    results = pd.DataFrame()

    for track_id in all_traj["track_id"].unique():
        single_traj = (
            all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
        )
        if len(single_traj) < min_length:
            continue

        # Calculate directionality for a single track

        single_traj = single_traj.sort_values("frame")
        start_point = single_traj.iloc[0][["x", "y"]].to_numpy()
        end_point = single_traj.iloc[-1][["x", "y"]].to_numpy()

        # Calculating Euclidean distance in 2D between start and end points
        euclidean_distance = np.linalg.norm(end_point - start_point)

        # Calculating the total path length in 2D
        deltas = np.linalg.norm(np.diff(single_traj[["x", "y"]].values, axis=0), axis=1)
        total_path_length = deltas.sum()

        # Calculating Directionality
        D = euclidean_distance / total_path_length if total_path_length != 0 else 0

        # Create DataFrame to store results
        df_tmp = pd.DataFrame({"track_id": [track_id], "directionality": [D]})

        # Append results to output DataFrame
        results = pd.concat([results, df_tmp])

    return results


def calculate_velocity(all_traj, deltat: float, pixel_size: float):
    """
    Calculates velocity of all tracks in a given file.

    Inputs:
        df containing coordintes of every trajectory of given input.
        deltat: time interval between frames in seconds.
        pixel_size: Size of the pixel in one dimension in um.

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

        # Extract x and y values
        x_values = single_traj.loc[:, "x"]
        y_values = single_traj.loc[:, "y"]

        # Calculate total displacement in x and y directions
        total_displacement_x = x_values.iloc[-1] - x_values.iloc[0]
        total_displacement_y = y_values.iloc[-1] - y_values.iloc[0]

        # Calculate the total time interval
        total_time = deltat * (
            single_traj.shape[0] - 1
        )  # assuming frames are continuous

        # Calculate the squared difference in um
        squared_diff_in_um = (
            np.square(total_displacement_x) + np.square(total_displacement_y)
        ) * np.square(pixel_size)

        # Calculate velocity
        velocity = np.sqrt(squared_diff_in_um) / total_time

        # Create DataFrame to store results
        df_tmp = pd.DataFrame({"track_id": [track_id], "velocity": [velocity]})

        # Append results to output DataFrame
        results = pd.concat([results, df_tmp])
        results = results.drop_duplicates().reset_index(drop=True)

    return results


def mobility_calculations(
    df: pd.DataFrame,
    deltat: float,
    pixel_size: float,
    window_size: int,
    step_size: int,
    max_lags: int,
) -> pd.DataFrame:
    all_results = []

    for track_id in df["track_id"].unique():
        traj = df[df["track_id"] == track_id].copy().sort_values("frame")
        if len(traj) < window_size:
            continue

        first_center = np.mean(
            traj.iloc[:window_size][["x", "y"]].values * pixel_size, axis=0
        )

        window_data = []

        for i in range(0, len(traj) - window_size + 1, step_size):
            window = traj.iloc[i : i + window_size]
            frames = window["frame"].values
            x = window["x"].values
            y = window["y"].values

            center = np.mean(window[["x", "y"]].values * pixel_size, axis=0)
            dist_origin = distance.euclidean(center, first_center)
            dist_nucleus = (
                window["distance_nucleus"].mean()
                if "distance_nucleus" in window.columns
                else np.nan
            )

            start, end = (
                np.array([x[0], y[0]]) * pixel_size,
                np.array([x[-1], y[-1]]) * pixel_size,
            )
            euclidean = np.linalg.norm(end - start)
            path_length = np.linalg.norm(
                np.diff(np.column_stack((x, y)) * pixel_size, axis=0), axis=1
            ).sum()
            directionality = euclidean / path_length if path_length != 0 else 0

            displacement_um = np.linalg.norm(end - start)
            velocity = displacement_um / ((window_size - 1) * deltat)

            dx = np.diff(x) * pixel_size
            dy = np.diff(y) * pixel_size
            squared_disp = dx**2 + dy**2
            inst_diff = (
                np.mean(squared_disp) / (4 * deltat)
                if len(squared_disp) > 0
                else np.nan
            )

            # TAMSD calculations
            tvalues = frames[:, None] - frames
            lags = []
            msds = []

            for lag in range(1, window_size):
                idx_x, idx_y = np.where(tvalues == lag)
                if len(idx_x) < 2:
                    continue
                squared_diffs = np.square(
                    window.iloc[idx_x][["x", "y"]].values
                    - window.iloc[idx_y][["x", "y"]].values
                )
                msd = np.mean(np.sum(squared_diffs, axis=1))
                lags.append(lag)
                msds.append(msd)

            if len(lags) >= 2:
                lags_arr = np.array(lags[:max_lags]) if max_lags else np.array(lags)
                msds_arr = np.array(msds[:max_lags]) if max_lags else np.array(msds)

                valid_idx = (lags_arr > 0) & (msds_arr > 0)
                log_lags = np.log(lags_arr[valid_idx]).reshape(-1, 1)
                log_msds = np.log(msds_arr[valid_idx])

                if len(log_lags) >= 2:
                    model = LinearRegression().fit(log_lags, log_msds)
                    slope = model.coef_[0]  # alpha
                else:
                    slope = np.nan
            else:
                slope = np.nan

            window_data.append(
                {
                    "track_id": track_id,
                    "window_id": i,
                    "sliding_alpha": slope,
                    "sliding_inst_diff_coeff": inst_diff,
                    "sliding_directionality": directionality,
                    "sliding_velocity": velocity,
                    "sliding_dist_origin": dist_origin,
                    "sliding_dist_nucleus": dist_nucleus,
                    "x": list(x),  # packed as list
                    "y": list(y),  # packed as list
                }
            )

        if window_data:
            all_results.append(pd.DataFrame(window_data))

    return pd.concat(all_results, ignore_index=True)


def mobility_calculations_improv(
    df: pd.DataFrame,
    deltat: float,
    pixel_size: float,
    window_size: int,
    step_size: int,
    max_lags: int,
) -> pd.DataFrame:
    all_results = []

    for track_id in df["track_id"].unique():
        traj = df[df["track_id"] == track_id].copy().sort_values("frame")
        if len(traj) < window_size:
            continue

        first_center = np.mean(
            traj.iloc[:window_size][["x", "y"]].values * pixel_size, axis=0
        )

        window_data = []

        for i in range(0, len(traj) - window_size + 1, step_size):
            window = traj.iloc[i : i + window_size]
            frames = window["frame"].values
            x = window["x"].values
            y = window["y"].values

            center = np.mean(window[["x", "y"]].values * pixel_size, axis=0)
            dist_origin = distance.euclidean(center, first_center)
            dist_nucleus = (
                window["distance_nucleus"].mean()
                if "distance_nucleus" in window.columns
                else np.nan
            )

            start, end = (
                np.array([x[0], y[0]]) * pixel_size,
                np.array([x[-1], y[-1]]) * pixel_size,
            )
            euclidean = np.linalg.norm(end - start)
            path_length = np.linalg.norm(
                np.diff(np.column_stack((x, y)) * pixel_size, axis=0), axis=1
            ).sum()
            directionality = euclidean / path_length if path_length != 0 else 0

            displacement_um = np.linalg.norm(end - start)
            velocity = displacement_um / ((window_size - 1) * deltat)

            dx = np.diff(x) * pixel_size
            dy = np.diff(y) * pixel_size
            squared_disp = dx**2 + dy**2
            inst_diff = (
                np.mean(squared_disp) / (4 * deltat)
                if len(squared_disp) > 0
                else np.nan
            )

            # TAMSD calculations
            tvalues = frames[:, None] - frames
            lags, msds = [], []

            for lag in range(1, window_size):
                idx_x, idx_y = np.where(tvalues == lag)
                if len(idx_x) < 2:
                    continue
                squared_diffs = np.square(
                    window.iloc[idx_x][["x", "y"]].values
                    - window.iloc[idx_y][["x", "y"]].values
                )
                msd = np.mean(np.sum(squared_diffs, axis=1)) * (pixel_size**2)
                lags.append(lag)
                msds.append(msd)

            slope_log = np.nan
            diff_coeff_real = np.nan

            if len(lags) >= 2:
                lags_arr = np.array(lags[:max_lags]) if max_lags else np.array(lags)
                msds_arr = np.array(msds[:max_lags]) if max_lags else np.array(msds)

                # -------- log-log fit for alpha --------
                valid_idx = (lags_arr > 0) & (msds_arr > 0)
                log_lags = np.log(lags_arr[valid_idx]).reshape(-1, 1)
                log_msds = np.log(msds_arr[valid_idx])
                if len(log_lags) >= 2:
                    model = LinearRegression().fit(log_lags, log_msds)
                    slope_log = model.coef_[0]  # alpha

                # -------- linear fit for D --------
                lag_times = (lags_arr * deltat).reshape(-1, 1)
                if len(lag_times) >= 2:
                    model_real = LinearRegression().fit(lag_times, msds_arr)
                    slope_real = model_real.coef_[0]
                    diff_coeff_real = slope_real / 4.0  # D = slope / (4Δt) in 2D

            window_data.append(
                {
                    "track_id": track_id,
                    "window_id": i,
                    "sliding_alpha": slope_log,
                    "sliding_diff_coeff": diff_coeff_real,
                    "sliding_inst_diff_coeff": inst_diff,
                    "sliding_directionality": directionality,
                    "sliding_velocity": velocity,
                    "sliding_dist_origin": dist_origin,
                    "sliding_dist_nucleus": dist_nucleus,
                    "x": list(x),
                    "y": list(y),
                }
            )

        if window_data:
            all_results.append(pd.DataFrame(window_data))

    return pd.concat(all_results, ignore_index=True)
