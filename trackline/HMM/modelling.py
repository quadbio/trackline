import pandas as pd
import numpy as np

import ast
import re

from hmmlearn import hmm

from tqdm import tqdm
from multiprocessing import Pool

# HMMM train function
def fit_and_refine_hmm(
    concatenated_series, df, lengths, n_states=3, n_mix=2, n_iter=10, n_restarts=10
):
    """
    Fits a GMM-HMM with n_states, then refines the state with the lowest mean input values by splitting it into two substates.

    Parameters:
    - concatenated_series: np.array of shape (N, features)
    - lengths: list of lengths for each sequence
    - df: original DataFrame to receive predicted states
    - n_states: number of states for the initial HMM
    - n_mix: number of Gaussian mixtures per state
    - n_iter: number of EM iterations
    - n_restarts: number of random initializations

    Returns:
    - df: DataFrame with updated 'predicted_state' column
    - best_model_3states: trained GMMHMM model
    """
    # First HMM fitting: 3-state model
    scores, models = [], []
    for idx in tqdm(range(n_restarts), desc="Fitting 3-state HMM"):
        model = hmm.GMMHMM(
            n_components=n_states,
            random_state=idx,
            n_iter=n_iter,
            n_mix=n_mix,
            covariance_type="full",
        )
        model.fit(concatenated_series, lengths=lengths)
        models.append(model)
        scores.append(model.score(concatenated_series))

    best_model_3states = models[np.argmax(scores)]
    print(f"Best model (3 components) had a score of {max(scores)}")

    # Predict states with best model
    predicted_states = best_model_3states.predict(concatenated_series)

    # Identify which state has the lowest mean value
    state_means = []
    for i in range(n_states):
        idxs = np.where(predicted_states == i)[0]
        if len(idxs) == 0:
            state_means.append(np.inf)
        else:
            state_means.append(np.mean(concatenated_series[idxs]))
    lowest_state = np.argmin(state_means)
    print(f"State {lowest_state} has lowest mean and will be refined")

    # Refine the lowest state
    refine_indices = np.where(predicted_states == lowest_state)[0]
    state_series = concatenated_series[refine_indices]
    state_lengths = [len(state_series)]  # you could split further if needed

    # Fit 2-state HMM to the selected state
    refined_scores, refined_models = [], []
    for idx in tqdm(range(n_restarts), desc="Refining lowest-valued state"):
        refined_model = hmm.GMMHMM(
            n_components=2,
            random_state=idx,
            n_iter=n_iter,
            n_mix=n_mix,
            covariance_type="full",
        )
        refined_model.fit(state_series, lengths=state_lengths)
        refined_models.append(refined_model)
        refined_scores.append(refined_model.score(state_series))

    best_refined_model = refined_models[np.argmax(refined_scores)]
    refined_predictions = best_refined_model.predict(state_series)

    # Relabel substates: majority becomes original state, minority gets new label (e.g., 3)
    counts = np.bincount(refined_predictions)
    majority_state = np.argmax(counts)
    mapped_substates = np.where(
        refined_predictions == majority_state, lowest_state, n_states
    )

    # Replace in original state array
    refined_states = np.copy(predicted_states)
    refined_states[refine_indices] = mapped_substates

    print("Final refined state labels:", np.unique(refined_states))

    # Assign to DataFrame
    assert len(refined_states) == len(df), "Mismatch in lengths"
    df.loc[:, "predicted_state"] = refined_states

    return df, best_model_3states, best_refined_model


# Run HMM on all datapoints
def predict_and_refine_states(
    concatenated_series, df, lengths, best_model_3states, best_refined_model
):
    """
    Applies a pre-trained 3-state HMM and a refined 2-state HMM to new data, and updates the DataFrame with predicted states.

    Parameters:
    - concatenated_series: np.array of shape (N, features)
    - df: DataFrame that matches the shape of the data
    - lengths: sequence lengths used for HMM prediction
    - best_model_3states: pretrained GMMHMM model with 3 states
    - best_refined_model: pretrained GMMHMM model with 2 states for refining the lowest mean state

    Returns:
    - df: updated DataFrame with 'predicted_state' column
    """
    # Predict initial states using the 3-state HMM
    predicted_states = best_model_3states.predict(concatenated_series, lengths=lengths)

    # Identify the state with the lowest mean alpha
    state_means = []
    for i in np.unique(predicted_states):
        idxs = np.where(predicted_states == i)[0]
        mean_val = np.mean(concatenated_series[idxs]) if len(idxs) > 0 else np.inf
        state_means.append(mean_val)
    lowest_state = np.argmin(state_means)
    print(f"Refining lowest-mean state: {lowest_state}")

    # Indices of data points belonging to lowest state
    refine_indices = np.where(predicted_states == lowest_state)[0]
    state_series = concatenated_series[refine_indices]

    # Predict substates using the refined model
    refined_predictions = best_refined_model.predict(state_series)

    # Relabel: majority gets original label, minority becomes new state (n_states = 3)
    counts = np.bincount(refined_predictions)
    majority_state = np.argmax(counts)
    mapped_substates = np.where(refined_predictions == majority_state, lowest_state, 3)

    # Update predicted states
    refined_states = np.copy(predicted_states)
    refined_states[refine_indices] = mapped_substates

    # Assign to DataFrame
    assert len(refined_states) == len(df), "Mismatch in lengths"
    df.loc[:, "predicted_state"] = refined_states

    return df


# Function to safely format and evaluate coordinate values
def format_and_eval_list(coord_str):
    """
    Cleans and safely evaluates a stringified list of coordinates.

    Converts space-separated numbers into comma-separated format and evaluates them
    as Python lists. Returns NaN on invalid input or parsing error.
    """
    if pd.isna(coord_str):  # Skip NaN values
        return np.nan
    try:
        # Ensure it's a string before applying regex
        coord_str = str(coord_str)
        formatted_str = re.sub(r"(\d)\s+(\d)", r"\1, \2", coord_str)
        return ast.literal_eval(formatted_str)
    except (ValueError, SyntaxError) as e:
        return np.nan  # Return np.nan if there's an error


# Functions to extract cell_comp, actin and tubulin intensities and assign them correctly to their respective coordinates in the sliding window df using multi processing
def process_tracklet(tracklet_id_group):
    """
    Ensures that the 'act_int_norm', 'tub_int_norm', and 'cell_comp' lists match the tracklet length.
    Fills with NaN or empty strings if data is invalid or lengths mismatch.
    """
    _, tracklet_group = tracklet_id_group
    tracklet_group = tracklet_group.sort_values(by="window_id")

    # Extract the lists from the first row
    act_int_values = tracklet_group["act_int_norm"].iloc[0]
    tub_int_values = tracklet_group["tub_int_norm"].iloc[0]
    cell_comp_values = tracklet_group["cell_comp"].iloc[0]

    # Initialize columns for the updated values
    act_int_updated = []
    tub_int_updated = []
    cell_comp_updated = []

    try:
        # Determine the range of values to use from the lists
        window_start = tracklet_group["window_id"].iloc[0]
        window_end = window_start + len(tracklet_group)

        # Extract the relevant segment
        act_int_segment = (
            act_int_values[window_start:window_end]
            if isinstance(act_int_values, list)
            else [np.nan] * len(tracklet_group)
        )
        tub_int_segment = (
            tub_int_values[window_start:window_end]
            if isinstance(tub_int_values, list)
            else [np.nan] * len(tracklet_group)
        )
        cell_comp_segment = (
            cell_comp_values[window_start:window_end]
            if isinstance(cell_comp_values, list)
            else [""] * len(tracklet_group)
        )

        # Handle cases where lengths don't match
        if (
            len(act_int_segment) != len(tracklet_group)
            or len(tub_int_segment) != len(tracklet_group)
            or len(cell_comp_segment) != len(tracklet_group)
        ):
            act_int_segment = [np.nan] * len(tracklet_group)
            tub_int_segment = [np.nan] * len(tracklet_group)
            cell_comp_segment = [""] * len(tracklet_group)

        act_int_updated = act_int_segment
        tub_int_updated = tub_int_segment
        cell_comp_updated = cell_comp_segment
    except Exception as e:
        # Assign NaN or empty string values in case of any errors
        act_int_updated = [np.nan] * len(tracklet_group)
        tub_int_updated = [np.nan] * len(tracklet_group)
        cell_comp_updated = [""] * len(tracklet_group)

    # Update the DataFrame with the new values
    tracklet_group["act_int_norm"] = act_int_updated
    tracklet_group["tub_int_norm"] = tub_int_updated
    tracklet_group["cell_comp"] = cell_comp_updated

    return tracklet_group


def extract_values_per_tracklet_parallel(df, n_jobs=4):
    """
    Applies `process_tracklet` to each unique tracklet in parallel.

    Processes the DataFrame grouped by 'unique_tracklet_id_global' and restores the original row order.
    """
    # Preserve original order by storing the index
    df = df.copy()  # Avoid modifying the original DataFrame
    original_index = df.index  # Store the original index

    # Split the DataFrame by unique_tracklet_id_global (maintaining order)
    grouped = list(df.groupby("unique_tracklet_id_global", sort=False))

    # Process tracklets in parallel
    with Pool(n_jobs) as pool:
        results = list(
            tqdm(
                pool.imap(process_tracklet, grouped),
                total=len(grouped),
                desc="Processing Tracklets",
            )
        )

    # Combine all results into a single DataFrame
    updated_df = pd.concat(results, axis=0)

    # Restore the original order
    updated_df = updated_df.loc[original_index]

    return updated_df


# Function to assign merged tracklet IDs
def assign_tracklet_ids_with_clean_states(df):

    """
    Assigns cleaned and merged tracklet IDs to segments of consecutive center states within each global track.

    Tracklets are defined by consecutive occurrences of the same `center_state` value within each `unique_track_id_global`.
    The function generates two new columns:
    - `unique_tracklet_id_merged`: integer ID for merged or extended tracklets
    - `center_state_clean`: cleaned-up state value after merging

    Merging and assignment rules:
    - Segments with ≥ 3 consecutive identical states form a valid tracklet and receive a unique tracklet ID.
    - Segments of length 2 are merged with the preceding segment if it exists, otherwise with the next.
    - Segments of length 1 are merged into the preceding tracklet if available, otherwise with the next segment.
    - Tracklet merging favors backward extension when both directions are possible.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing columns:
        - 'unique_track_id_global': identifier for each full track
        - 'center_state': raw state labels per timepoint

    Returns
    -------
    pd.DataFrame
        Modified DataFrame with new columns:
        - 'unique_tracklet_id_merged'
        - 'center_state_clean'
    """

    df[
        "unique_tracklet_id_merged"
    ] = pd.NA  # Column contains new tracklet id for merged tracklets WITHIN a track
    df["center_state_clean"] = pd.NA  # Cleaned up center states
    current_tracklet_id = 0

    # Get unique track IDs and initialize tqdm progress bar
    unique_track_ids = df["unique_track_id_global"].unique()
    with tqdm(
        total=len(unique_track_ids), desc="Assigning tracklet IDs and cleaning states"
    ) as pbar:
        for track_id in unique_track_ids:
            track_data = df[df["unique_track_id_global"] == track_id]
            center_states = track_data["center_state"].values
            indices = track_data.index

            start_idx = 0

            while start_idx < len(center_states):
                end_idx = start_idx

                # Identify consecutive states
                while (
                    end_idx + 1 < len(center_states)
                    and center_states[end_idx + 1] == center_states[start_idx]
                ):
                    end_idx += 1

                # Handle tracklet assignment
                segment_length = end_idx - start_idx + 1

                if segment_length >= 3:
                    # Assign tracklet ID if segment length is >= 3
                    df.loc[
                        indices[start_idx : end_idx + 1], "unique_tracklet_id_merged"
                    ] = current_tracklet_id
                    df.loc[
                        indices[start_idx : end_idx + 1], "center_state_clean"
                    ] = center_states[start_idx]
                    current_tracklet_id += 1
                else:
                    # Merge short tracklets (length = 1 or 2)
                    if segment_length == 1:
                        # Single coordinate: assign to previous or next tracklet
                        if start_idx > 0:
                            # Merge with previous
                            prev_tracklet_id = df.loc[
                                indices[start_idx - 1], "unique_tracklet_id_merged"
                            ]
                            df.loc[
                                indices[start_idx], "unique_tracklet_id_merged"
                            ] = prev_tracklet_id
                            df.loc[indices[start_idx], "center_state_clean"] = df.loc[
                                indices[start_idx - 1], "center_state_clean"
                            ]
                        elif end_idx + 1 < len(center_states):
                            # Merge with next
                            next_tracklet_id = current_tracklet_id
                            df.loc[
                                indices[start_idx], "unique_tracklet_id_merged"
                            ] = next_tracklet_id
                            df.loc[
                                indices[start_idx], "center_state_clean"
                            ] = center_states[end_idx + 1]
                    elif segment_length == 2:
                        # Two coordinates: merge fully with previous or next
                        if start_idx > 0:
                            # Merge all with previous
                            prev_tracklet_id = df.loc[
                                indices[start_idx - 1], "unique_tracklet_id_merged"
                            ]
                            df.loc[
                                indices[start_idx : end_idx + 1],
                                "unique_tracklet_id_merged",
                            ] = prev_tracklet_id
                            df.loc[
                                indices[start_idx : end_idx + 1], "center_state_clean"
                            ] = df.loc[indices[start_idx - 1], "center_state_clean"]
                        elif end_idx + 1 < len(center_states):
                            # Merge all with next
                            next_tracklet_id = current_tracklet_id
                            df.loc[
                                indices[start_idx : end_idx + 1],
                                "unique_tracklet_id_merged",
                            ] = next_tracklet_id
                            df.loc[
                                indices[start_idx : end_idx + 1], "center_state_clean"
                            ] = center_states[end_idx + 1]

                start_idx = end_idx + 1

            # Update progress bar after processing each track
            pbar.update(1)

    return df


# Function to assign final tracklet identities based on cleaned up states
def assign_final_tracklet_ids(df):

    """
    Assigns final tracklet IDs based on transitions in cleaned center states.

    This function processes each `unique_track_id_global` independently and assigns a unique `unique_tracklet_id_final`
    whenever the value in `center_state_clean` changes. This results in distinct tracklets representing uninterrupted
    sequences of a given state, after prior cleanup and merging.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with columns:
        - 'unique_track_id_global': identifier for each full track
        - 'center_state_clean': cleaned and merged state values

    Returns
    -------
    pd.DataFrame
        Modified DataFrame with a new column:
        - 'unique_tracklet_id_final': final tracklet ID after detecting state transitions
    """

    df = df.copy()
    df["unique_tracklet_id_final"] = pd.NA  # Initialize column

    current_tracklet_id = 0
    unique_track_ids = df["unique_track_id_global"].unique()

    with tqdm(total=len(unique_track_ids), desc="Assigning final tracklet IDs") as pbar:
        for track_id in unique_track_ids:
            track_data = df[df["unique_track_id_global"] == track_id]
            prev_state = None

            for idx, row in track_data.iterrows():
                state = row["center_state_clean"]

                # Skip rows with invalid state
                if pd.isna(state):
                    df.drop(index=idx, inplace=True)
                    continue

                if state != prev_state:
                    current_tracklet_id += 1

                df.at[idx, "unique_tracklet_id_final"] = current_tracklet_id
                prev_state = state

            pbar.update(1)

    return df
