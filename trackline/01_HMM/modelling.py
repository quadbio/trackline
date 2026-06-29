import pandas as pd
import numpy as np

import ast
import re

from hmmlearn import hmm

from tqdm import tqdm
from multiprocessing import Pool

# Train hierarchical GaussianHMM and predict hidden states


def gaussian_hmm_hierarchical(tracks, frac=0.01, random_state=42):
    """
    Train hierarchical Gaussian HMMs on a subsample of tracks (frac)
    and apply predictions to the full tracks dataframe.
    """

    np.random.seed(random_state)

    # -------------------------------
    # 1. Subsample from tracks
    # -------------------------------
    track_ids = tracks["unique_track_id_global"].unique()
    subsample_size = max(1, int(frac * len(track_ids)))  # ensure at least one
    subsampled_ids = np.random.choice(track_ids, size=subsample_size, replace=False)
    tracks_sub = tracks[tracks["unique_track_id_global"].isin(subsampled_ids)].copy()

    # -------------------------------
    # 2. Prepare series + lengths (consistent NaN handling)
    # -------------------------------
    clean_sub = tracks_sub.dropna(subset=["sliding_diff_coeff_scaled"]).copy()

    # Remove any tracks with fewer than 2 points — HMMs can’t handle single observations
    valid_ids = (
        clean_sub.groupby("unique_track_id_global")
        .filter(lambda x: len(x) >= 2)["unique_track_id_global"]
        .unique()
    )
    clean_sub = clean_sub[clean_sub["unique_track_id_global"].isin(valid_ids)]

    features_sub = clean_sub[["sliding_diff_coeff_scaled"]].values.astype(float)
    lengths_sub = clean_sub.groupby("unique_track_id_global").size().tolist()

    # Sanity check
    assert sum(lengths_sub) == len(
        features_sub
    ), "Length mismatch between data and sequence lengths."

    # -------------------------------
    # 3. Train coarse HMM (3 states)
    # -------------------------------
    scores, models = [], []
    for idx in tqdm(range(100), desc="Training coarse models"):
        model = hmm.GaussianHMM(
            n_components=3, covariance_type="full", n_iter=100, random_state=idx
        )
        model.fit(features_sub, lengths=lengths_sub)
        models.append(model)
        scores.append(model.score(features_sub))

    best_model = models[np.argmax(scores)]

    # -------------------------------
    # 4. Predict coarse states on subsample (to find refinement target)
    # -------------------------------
    clean_sub["predicted_state"] = best_model.predict(features_sub)

    # Identify lowest-D state for refinement
    state_means = clean_sub.groupby("predicted_state")[
        "sliding_diff_coeff_scaled"
    ].mean()
    state_to_refine = state_means.idxmin()

    # -------------------------------
    # 5. Train refined HMM (2 states)
    # -------------------------------
    sub_state = clean_sub[clean_sub["predicted_state"] == state_to_refine]
    if len(sub_state) < 10:
        raise ValueError("Too few samples in state_to_refine for refinement.")

    state_series_train = sub_state[["sliding_diff_coeff_scaled"]].values
    state_lengths_train = sub_state.groupby("unique_track_id_global").size().tolist()

    refined_scores, refined_models = [], []
    for idx in tqdm(range(100), desc="Training refined models"):
        model = hmm.GaussianHMM(
            n_components=2, covariance_type="full", n_iter=100, random_state=idx
        )
        model.fit(state_series_train, lengths=state_lengths_train)
        refined_models.append(model)
        refined_scores.append(model.score(state_series_train))

    best_refined_model = refined_models[np.argmax(refined_scores)]

    # -------------------------------
    # 6. Apply to full dataset
    # -------------------------------
    tracks = tracks.dropna(subset=["sliding_diff_coeff_scaled"]).copy()
    features_full = tracks[["sliding_diff_coeff_scaled"]].values
    predicted_states_full = best_model.predict(features_full)

    tracks["predicted_state"] = predicted_states_full

    # Refine lowest-D state
    full_state_mask = tracks["predicted_state"] == state_to_refine
    if full_state_mask.any():
        X_refine_full = tracks.loc[
            full_state_mask, ["sliding_diff_coeff_scaled"]
        ].values
        refined_predictions = best_refined_model.predict(X_refine_full)

        # Map refined states
        counts = np.bincount(refined_predictions)
        majority_state = np.argmax(counts)
        new_state_label = int(tracks["predicted_state"].max() + 1)
        mapped_predictions = np.where(
            refined_predictions == majority_state, state_to_refine, new_state_label
        )

        tracks.loc[full_state_mask, "predicted_state"] = mapped_predictions

    print("Final states after refinement:", np.unique(tracks["predicted_state"]))
    return (
        tracks,
        scores,
        models,
        refined_scores,
        refined_models,
        best_model,
        best_refined_model,
    )


def apply_hierarchical_hmm_predictions(tracks, best_model, best_refined_model):
    """
    Apply hierarchical Gaussian HMM predictions to the full dataset using pre-trained models.

    Parameters
    ----------
    tracks : pd.DataFrame
        Full dataset containing 'sliding_diff_coeff_scaled' and 'unique_track_id_global'.
    best_model : hmm.GaussianHMM
        Pre-trained coarse (3-state) Gaussian HMM model.
    best_refined_model : hmm.GaussianHMM
        Pre-trained refined (2-state) Gaussian HMM model trained on the lowest-D state.

    Returns
    -------
    tracks : pd.DataFrame
        Copy of input dataframe with integer 'predicted_state' column (refined where applicable).
    """

    tracks = tracks.copy()

    # -------------------------------
    # 1. Drop NaNs before prediction
    # -------------------------------
    valid_mask = tracks["sliding_diff_coeff_scaled"].notna()
    features_full = tracks.loc[valid_mask, ["sliding_diff_coeff_scaled"]].values

    # -------------------------------
    # 2. Predict coarse HMM states
    # -------------------------------
    predicted_states_full = best_model.predict(features_full).astype(int)
    tracks.loc[valid_mask, "predicted_state"] = predicted_states_full

    # -------------------------------
    # 3. Identify refinement target
    # -------------------------------
    state_means = (
        tracks.loc[valid_mask]
        .groupby("predicted_state")["sliding_diff_coeff_scaled"]
        .mean()
    )
    state_to_refine = int(state_means.idxmin())

    # -------------------------------
    # 4. Refine lowest-D state with second HMM
    # -------------------------------
    full_state_mask = (tracks["predicted_state"] == state_to_refine) & valid_mask
    if full_state_mask.any():
        X_refine_full = tracks.loc[
            full_state_mask, ["sliding_diff_coeff_scaled"]
        ].values
        refined_predictions = best_refined_model.predict(X_refine_full).astype(int)

        # Map refined states to global labels
        counts = np.bincount(refined_predictions)
        majority_state = int(np.argmax(counts))
        new_state_label = int(tracks["predicted_state"].max() + 1)
        mapped_predictions = np.where(
            refined_predictions == majority_state, state_to_refine, new_state_label
        ).astype(int)

        tracks.loc[full_state_mask, "predicted_state"] = mapped_predictions

    # Ensure integer dtype overall
    tracks["predicted_state"] = tracks["predicted_state"].astype(
        "Int64"
    )  # pandas nullable int

    print(
        "Final unique states after refinement:",
        np.sort(tracks["predicted_state"].dropna().unique()),
    )
    return tracks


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
