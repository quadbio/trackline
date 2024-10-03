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


def calculate_sliding_tamsd_with_slope(
    df: pd.DataFrame, window_size: int, step_size: int, max_lags: int = None
):
    """Calculates time-averaged MSDs of all tracks in a given ROI using sliding windows and also calculates the slope of each MSD curve.

    Inputs:
        df: DataFrame containing coordinates of all trajectories in an ROI, sorted by frame.
        window_size: Size of the sliding window.
        step_size: Step size for sliding the window.
        max_lags: Maximum number of lags to consider for linear regression fitting.

    Return:
        results: DataFrame containing track_id, window_id, slope, x_values, and y_values for each window.
    """
    results_list = []

    # Iterate over each unique track_id
    for track_id in df["track_id"].unique():
        single_traj = df[df["track_id"] == track_id].copy()

        window_index = []
        final_lags = []
        tamsd = []
        x_values_list = []
        y_values_list = []

        # Loop over sliding windows
        for i in range(0, len(single_traj) - window_size + 1, step_size):
            window_traj = single_traj.iloc[
                i : i + window_size
            ]  # Get data for the current window
            x_values = window_traj["x"].values
            y_values = window_traj["y"].values
            x_values_list.append(x_values)
            y_values_list.append(y_values)

            # Calculate pair-wise differences within the window
            tvalues_window = window_traj["frame"].values
            tvalues_window = tvalues_window[:, None] - tvalues_window

            for lag in range(1, len(window_traj) + 1):
                x, y = np.where(tvalues_window == lag)

                if len(x) < 2:  # Skip if less than 2 points in the window for given lag
                    continue

                tmp_tamsd = np.mean(
                    np.square(
                        window_traj.iloc[x][["x", "y"]].values
                        - window_traj.iloc[y][["x", "y"]].values
                    )
                )

                final_lags.append(lag)
                tamsd.append(tmp_tamsd)
                window_index.append(i)

        # Create DataFrame with time-averaged MSDs for the current track
        df_window = pd.DataFrame(
            {"window_index": window_index, "lags": final_lags, "tamsd": tamsd}
        )

        # Calculate the slope for each window using linear regression
        slopes = []
        for i, window in df_window.groupby("window_index"):
            model = LinearRegression()
            x_values = window["lags"].values.reshape(-1, 1)
            y_values = window["tamsd"].values

            # If max_lags is specified, use only the first max_lags lags
            if max_lags is not None:
                x_values = x_values[:max_lags]
                y_values = y_values[:max_lags]

            model.fit(x_values, y_values)
            slopes.append(model.coef_[0])

        # Create a results DataFrame for the current track
        track_results = pd.DataFrame(
            {
                "track_id": track_id,
                "window_id": np.arange(len(slopes)),
                "slope": slopes,
                "x_values": x_values_list[: len(slopes)],
                "y_values": y_values_list[: len(slopes)],
            }
        )

        # Append the results to the main list
        results_list.append(track_results)

    # Concatenate all results into a single DataFrame
    results = pd.concat(results_list, ignore_index=True)

    return results


def calculate_sliding_alpha_from_tamsd_plus_single_tamsd(
    df: pd.DataFrame,
    window_size: int,
    step_size: int,
    pixel_size: float,
    deltat: float,
    max_lags: int = None,
):
    """Calculates time-averaged MSDs of all tracks in a given ROI using sliding windows and extracts the slope of each MSD curve.
       Calculates average single displacement.

    Inputs:
        df: DataFrame containing coordinates of every trajectory in an ROI, sorted by "frame".
        window_size: Size of the sliding window.
        step_size: Step size for sliding the window.
        max_lags: Maximum number of lags to consider for linear regression fitting.
        pixel_size: Size of a pixel in micrometers.
        deltat: Time interval between frames in seconds.


    Return:
        results: DataFrame containing track_id, window_id, the slope of each MSD curve and the tamsd at the first lag for each window.
    """
    results_list = []

    # Iterate over each unique track_id
    for track_id in df["track_id"].unique():
        single_traj = df[df["track_id"] == track_id].copy()
        tvalues = single_traj["frame"].values
        tvalues = tvalues[:, None] - tvalues

        window_index = []
        final_lags = []
        tamsd = []
        x_values_list = []
        y_values_list = []

        # Loop over sliding windows
        for i in range(0, len(single_traj) - window_size + 1, step_size):
            window_traj = single_traj.iloc[
                i : i + window_size
            ]  # Get data for the current window
            x_values = window_traj["x"].values
            y_values = window_traj["y"].values
            x_values_list.append(x_values)
            y_values_list.append(y_values)

            # Calculate pair-wise differences within the window
            tvalues_window = window_traj["frame"].values
            tvalues_window = tvalues_window[:, None] - tvalues_window

            for lag in range(1, len(window_traj) + 1):
                x, y = np.where(tvalues_window == lag)

                if len(x) < 2:  # Skip if less than 2 points in the window for given lag
                    continue

                tmp_tamsd = np.mean(
                    np.square(
                        window_traj.iloc[x][["x", "y"]].values
                        - window_traj.iloc[y][["x", "y"]].values
                    )
                )

                final_lags.append(lag)
                tamsd.append(tmp_tamsd)
                window_index.append(i)

        # Create DataFrame with time-averaged MSDs for the current track
        df_window = pd.DataFrame(
            {"window_index": window_index, "lags": final_lags, "tamsd": tamsd}
        )

        # Calculate the slope for each window using linear regression
        slopes = []
        first_lag_tamsd = []  # To store the tamsd for the first lag (lag == 1)

        for i, window in df_window.groupby("window_index"):
            model = LinearRegression()
            x_values = window["lags"].values.reshape(-1, 1)
            y_values = window["tamsd"].values

            # If max_lags is specified, use only the first max_lags lags
            if max_lags is not None:
                x_values = x_values[:max_lags]
                y_values = y_values[:max_lags]

            model.fit(x_values, y_values)
            slopes.append(model.coef_[0])

            # Find tamsd for the first lag
            first_lag_value = window[window["lags"] == 1]["tamsd"].values
            if len(first_lag_value) > 0:
                first_lag_tamsd.append(first_lag_value[0])
            else:
                first_lag_tamsd.append(
                    np.nan
                )  # Handle case where there's no first lag value

        # Create a results DataFrame for the current track
        track_results = pd.DataFrame(
            {
                "track_id": track_id,
                "window_id": np.arange(len(slopes)),
                "slope": slopes,
                "single_displacement": first_lag_tamsd,  # Append first lag tamsd to results
                "x_values": x_values_list[: len(slopes)],
                "y_values": y_values_list[: len(slopes)],
            }
        )

        # Append the results to the main list
        results_list.append(track_results)

    # Concatenate all results into a single DataFrame
    results = pd.concat(results_list, ignore_index=True)

    return results


def calculate_sliding_inst_diff_coeff(
    df: pd.DataFrame, deltat: float, pixel_size: float, window_size: int, step_size: int
):
    """Calculates the instantaneous diffusion coefficients of all tracks in a given ROI using sliding windows.

    Inputs:
        df: DataFrame containing coordinates of all trajectories in an ROI, sorted by frame.
        window_size: Size of the sliding window.
        step_size: Step size for sliding the window.
        deltat: Time interval between frames in seconds.
        pixel_size: Size of the pixel in one dimension in um.

    Return:
        results: DataFrame containing track_id, window_id, and instantaneous diffusion coefficient for each window.
    """
    results_list = []

    # Iterate over each unique track_id
    for track_id in df["track_id"].unique():
        single_traj = df[df["track_id"] == track_id].copy().sort_values(by="frame")

        window_id = 0

        # Loop over sliding windows
        for i in range(0, len(single_traj) - window_size + 1, step_size):
            window_traj = single_traj.iloc[
                i : i + window_size
            ]  # Get data for the current window

            # Extract x and y values
            x_values = window_traj["x"].values
            y_values = window_traj["y"].values

            # Calculate the displacement between current and previous positions and convert from pixels to micrometers
            displacement_x_um = (x_values - np.roll(x_values, shift=1)) * pixel_size
            displacement_y_um = (y_values - np.roll(y_values, shift=1)) * pixel_size

            # Calculate the squared difference in micrometers
            squared_diff_in_um = np.square(displacement_x_um) + np.square(
                displacement_y_um
            )

            # Remove the first element because it does not have a previous point to compare to
            squared_diff_in_um = squared_diff_in_um[1:]

            if len(squared_diff_in_um) > 0:
                # Calculate the mean diffusion coefficient D
                diff = squared_diff_in_um.mean() / (4 * deltat)

                # Create a results DataFrame for the current track and window
                track_results = pd.DataFrame(
                    {
                        "track_id": [track_id],
                        "window_id": [window_id],
                        "sliding_inst_diff_coeff": [diff],
                    }
                )

                # Append the results to the main list
                results_list.append(track_results)

            window_id += 1

    # Concatenate all results into a single DataFrame
    results = pd.concat(results_list, ignore_index=True)

    return results


def calculate_sliding_directionality(
    df: pd.DataFrame, pixel_size: float, window_size: int, step_size: int
):
    """Calculates the directionality of all tracks in a given ROI using sliding windows.

    Inputs:
        df: DataFrame containing coordinates of all trajectories in an ROI, sorted by frame.
        deltat: Time interval between frames in seconds.
        pixel_size: Size of the pixel in one dimension in um.
        window_size: Size of the sliding window.
        step_size: Step size for sliding the window.

    Return:
        results: DataFrame containing track_id, window_id, and directionality for each window.
    """
    results_list = []

    # Iterate over each unique track_id
    for track_id in df["track_id"].unique():
        single_traj = df[df["track_id"] == track_id].copy().sort_values(by="frame")

        window_id = 0

        # Loop over sliding windows
        for i in range(0, len(single_traj) - window_size + 1, step_size):
            window_traj = single_traj.iloc[
                i : i + window_size
            ]  # Get data for the current window

            # Extract x and y values
            x_values = window_traj["x"].values * pixel_size
            y_values = window_traj["y"].values * pixel_size

            # Calculate directionality for a single window
            start_point = np.array([x_values[0], y_values[0]])
            end_point = np.array([x_values[-1], y_values[-1]])

            # Calculate Euclidean distance in 2D between start and end points
            euclidean_distance = np.linalg.norm(end_point - start_point)

            # Calculate the total path length in 2D
            deltas = np.linalg.norm(
                np.diff(np.column_stack((x_values, y_values)), axis=0), axis=1
            )
            total_path_length = deltas.sum()

            # Calculate Directionality
            D = euclidean_distance / total_path_length if total_path_length != 0 else 0

            # Create a results DataFrame for the current track and window
            track_results = pd.DataFrame(
                {
                    "track_id": [track_id],
                    "window_id": [window_id],
                    "sliding_directionality": [D],
                }
            )

            # Append the results to the main list
            results_list.append(track_results)

            window_id += 1

    # Concatenate all results into a single DataFrame
    results = pd.concat(results_list, ignore_index=True)

    return results


def calculate_sliding_velocity(
    df: pd.DataFrame, deltat: float, pixel_size: float, window_size: int, step_size: int
):
    """Calculates the velocity of all tracks in a given ROI using sliding windows.

    Inputs:
        df: DataFrame containing coordinates of all trajectories in an ROI, sorted by frame.
        deltat: Time interval between frames in seconds.
        pixel_size: Size of the pixel in one dimension in um.
        window_size: Size of the sliding window.
        step_size: Step size for sliding the window.

    Return:
        results: DataFrame containing track_id, window_id, and velocity for each window.
    """
    results_list = []

    # Iterate over each unique track_id
    for track_id in df["track_id"].unique():
        single_traj = df[df["track_id"] == track_id].copy().sort_values(by="frame")

        window_id = 0

        # Loop over sliding windows
        for i in range(0, len(single_traj) - window_size + 1, step_size):
            window_traj = single_traj.iloc[
                i : i + window_size
            ]  # Get data for the current window

            # Extract x and y values
            x_values = window_traj["x"].values
            y_values = window_traj["y"].values

            # Calculate the total displacement between the first and last points in the window
            displacement_x_um = (x_values[-1] - x_values[0]) * pixel_size
            displacement_y_um = (y_values[-1] - y_values[0]) * pixel_size

            # Calculate the total displacement in um
            total_displacement_um = np.sqrt(
                np.square(displacement_x_um) + np.square(displacement_y_um)
            )

            # Calculate the velocity
            velocity = total_displacement_um / ((window_size - 1) * deltat)

            # Create a results DataFrame for the current track and window
            track_results = pd.DataFrame(
                {
                    "track_id": [track_id],
                    "window_id": [window_id],
                    "sliding_velocity": [velocity],
                }
            )

            # Append the results to the main list
            results_list.append(track_results)

            window_id += 1

    # Concatenate all results into a single DataFrame
    results = pd.concat(results_list, ignore_index=True)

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
