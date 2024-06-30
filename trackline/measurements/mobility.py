import trackline
import scanpy as sc
import pandas as pd
import anndata as ad
import numpy as np
import skimage as ski
from sklearn.linear_model import LinearRegression

def inst_diff_coeff(
    all_traj: pd.DataFrame, deltat: float, pixel_size: float
):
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
        single_traj = all_traj[all_traj["track_id"] == track_id].copy().sort_values(by="frame")
                    
        # Calculate diffusion coefficient for single trajectory

        # Extract x and y values
        x_values = single_traj.loc[:, "x"] 
        y_values = single_traj.loc[:, "y"] 
    
        # Calculate the squared difference between current and previous positions and multiply by squared pixel size to convert from pixels to um
        squared_diff_in_um = (np.square(x_values - x_values.shift(1)) + np.square(y_values - y_values.shift(1))) * np.square(pixel_size)
    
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
    all_traj: pd.DataFrame, pixel_size: float, deltat: float, min_points: int = 1, min_length: int = 5, percent_points=0.2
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
            first_lag_msd = traj["tamsd"].iloc[0] * (pixel_size ** 2) / deltat  # Convert first lag MSD to micrometers^2/sec
        else:
            first_lag_msd = np.nan
        output.append((track_id, alpha, first_lag_msd))

    return pd.DataFrame(output, columns=["track_id", "alpha", "first_lag_msd"])