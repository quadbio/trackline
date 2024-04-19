import trackline
import scanpy as sc
import pandas as pd
import anndata as ad
import numpy as np
import skimage as ski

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