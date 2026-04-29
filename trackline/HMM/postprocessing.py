import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from joblib import Parallel, delayed

from tqdm import tqdm


def calculate_tracklet_metrics(
    all_traj: pd.DataFrame,
    deltat: float,
    pixel_size: float,
    min_length: int = 3,
    percent_points: float = 0.5,
    min_points: int = 1,
):
    """
    Computes directionality, alpha (log TAMSD), diffusion coefficient (TAMSD, µm²/s),
    instantaneous diffusion coefficient (µm²/s), distance to origin, and distance to nucleus.

    Strategy:
    - All calculations in pixel space
    - Convert diffusion coefficients to µm²/s at the end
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

        coords_px = single_traj[["x", "y"]].values

        # -------------------------------
        # Directionality
        # -------------------------------
        if len(single_traj) >= min_length:
            start_point = coords_px[0]
            end_point = coords_px[-1]

            euclidean_distance = np.linalg.norm(end_point - start_point)
            deltas = np.linalg.norm(np.diff(coords_px, axis=0), axis=1)
            total_path_length = deltas.sum()

            directionality = (
                euclidean_distance / total_path_length
                if total_path_length != 0
                else np.nan
            )
        else:
            directionality = np.nan

        # -------------------------------
        # Alpha + TAMSD slope (pixel space)
        # -------------------------------
        alpha = np.nan
        slope_px = np.nan  # <-- slope in px²/frame

        if len(single_traj) >= 3:
            lags = np.arange(1, len(coords_px))
            tamsd = []
            valid_lags = []

            for lag in lags:
                disp = coords_px[lag:] - coords_px[:-lag]
                sq_disp = np.sum(disp**2, axis=1)

                if len(sq_disp) < min_points:
                    continue

                tamsd.append(np.mean(sq_disp))
                valid_lags.append(lag)

            if len(valid_lags) >= 1:
                df_tmp = pd.DataFrame({"lags": valid_lags, "tamsd": tamsd})

                # --- log-log fit (alpha)
                x_log = np.log10(df_tmp["lags"])
                y_log = np.log10(df_tmp["tamsd"])

                if len(df_tmp) <= min_length:
                    num_points = len(df_tmp)
                else:
                    num_points = max(min_length, int(len(df_tmp) * percent_points))

                model_log = LinearRegression()
                model_log.fit(
                    x_log.to_numpy().reshape(-1, 1)[:num_points],
                    y_log.to_numpy()[:num_points],
                )
                alpha = model_log.coef_[0].round(4)

                # --- linear fit (slope in px²/frame)
                model_lin = LinearRegression()
                model_lin.fit(
                    df_tmp["lags"].to_numpy().reshape(-1, 1)[:num_points],
                    df_tmp["tamsd"].to_numpy()[:num_points],
                )
                slope_px = model_lin.coef_[0]

        # -------------------------------
        # Convert slope → diffusion coefficient (µm²/s)
        # -------------------------------
        if not np.isnan(slope_px):
            diff_coeff = (slope_px * (pixel_size**2)) / (4 * deltat)
            diff_coeff = round(diff_coeff, 6)
        else:
            diff_coeff = np.nan

        # -------------------------------
        # Instantaneous Diffusion Coefficient (µm²/s)
        # -------------------------------
        if len(single_traj) >= 2:
            disp_px = np.diff(coords_px, axis=0)
            sq_disp_px = np.sum(disp_px**2, axis=1)

            inst_diff_coeff = sq_disp_px.mean() * (pixel_size**2) / (4 * deltat)
        else:
            inst_diff_coeff = np.nan

        # -------------------------------
        # Distance to origin
        # -------------------------------
        dist_origin = np.linalg.norm(coords_px[-1] - coords_px[0])

        # -------------------------------
        # Distance to nucleus
        # -------------------------------
        dist_nucleus = (
            single_traj["sliding_dist_nucleus"].iloc[-1]
            - single_traj["sliding_dist_nucleus"].iloc[0]
        )

        # -------------------------------
        # Append results
        # -------------------------------
        results.append(
            (
                tracklet_id,
                directionality,
                diff_coeff,
                alpha,
                inst_diff_coeff,
                dist_origin,
                dist_nucleus,
            )
        )

    # -------------------------------
    # Final DataFrame
    # -------------------------------
    tracklet_metrics_df = pd.DataFrame(
        results,
        columns=[
            "unique_tracklet_id_final",
            "directionality_final_tracklet",
            "diff_coeff_final_tracklet",
            "alpha_final_tracklet",
            "inst_diff_coeff_final_tracklet",
            "sliding_dist_origin_final_tracklet",
            "sliding_dist_nucleus_final_tracklet",
        ],
    )

    return tracklet_metrics_df


def identify_alpha_chains(tracks, alpha_thresh=1.7, dir_thresh=0.85, min_length=8):
    """
    Identify chains of consecutive tracklets where:
      - alpha_final_tracklet > alpha_thresh
      - directionality_final_tracklet > dir_thresh

    Parameters
    ----------
    tracks : pd.DataFrame
        DataFrame with columns 'unique_track_id_global', 'unique_tracklet_id_final',
        'alpha_final_tracklet', 'directionality_final_tracklet'
    alpha_thresh : float
        Threshold for alpha to include tracklet in a chain
    dir_thresh : float
        Threshold for directionality to include tracklet in a chain
    min_length : int
        Minimum combined tracklet length to consider a valid chain

    Returns
    -------
    valid_tracklets_df : pd.DataFrame
        Subset of tracks that belong to valid chains
    chains : list of list of int
        List of chains; each chain is a list of tracklet IDs
    """

    # --- Step 1: tracklet lengths ---
    tracklet_lengths = tracks.groupby("unique_tracklet_id_final").size()
    tracks["tracklet_length"] = tracks["unique_tracklet_id_final"].map(tracklet_lengths)

    # --- Step 2: sort for sequential logic ---
    tracks = tracks.sort_values(
        by=["unique_track_id_global", "unique_tracklet_id_final"]
    ).reset_index(drop=True)

    # --- Step 3: identify chains ---
    valid_tracklet_ids = set()
    chains = []

    for track_id, group in tqdm(
        tracks.groupby("unique_track_id_global"),
        total=tracks["unique_track_id_global"].nunique(),
        desc="Processing tracks",
    ):
        unique_tracklets = group.drop_duplicates(subset="unique_tracklet_id_final")
        run_ids = []
        run_length = 0
        prev_tid = None

        for row in unique_tracklets.itertuples():
            # Break run if tracklet IDs are non-consecutive
            if prev_tid is not None and row.unique_tracklet_id_final != prev_tid + 1:
                if run_length >= min_length:
                    valid_tracklet_ids.update(run_ids)
                    chains.append(run_ids.copy())
                run_ids = []
                run_length = 0

            # Add to run if alpha and directionality both exceed thresholds
            if (row.alpha_final_tracklet > alpha_thresh) and (
                row.directionality_final_tracklet > dir_thresh
            ):
                run_ids.append(row.unique_tracklet_id_final)
                run_length += row.tracklet_length
            else:
                if run_length >= min_length:
                    valid_tracklet_ids.update(run_ids)
                    chains.append(run_ids.copy())
                run_ids = []
                run_length = 0

            prev_tid = row.unique_tracklet_id_final

        # End-of-group check
        if run_length >= min_length:
            valid_tracklet_ids.update(run_ids)
            chains.append(run_ids.copy())

    # --- Step 4: filter tracks ---
    valid_tracklets_df = tracks[
        tracks["unique_tracklet_id_final"].isin(valid_tracklet_ids)
    ]

    # --- Step 5: report ---
    percentage = (len(valid_tracklets_df) / len(tracks)) * 100
    print(
        f"Percentage of tracklets part of qualifying alpha + directionality chains: {percentage:.2f}%"
    )

    return valid_tracklets_df, chains


def assign_and_merge_chains(
    tracks, alpha_thresh=1.7, dir_thresh=0.85, min_length=8, n_jobs=None
):
    """
    Identify chains of consecutive tracklets where:
      - alpha_final_tracklet > alpha_thresh
      - directionality_final_tracklet > dir_thresh
    Merge them into new tracklet IDs (overwriting unique_tracklet_id_final),
    and assign state 4 to all tracklets in those chains.
    Parallelized across unique_track_id_global.

    Parameters
    ----------
    tracks : pd.DataFrame
        Must contain ['unique_track_id_global', 'unique_tracklet_id_final',
        'alpha_final_tracklet', 'directionality_final_tracklet'].
    alpha_thresh : float
        Threshold for alpha to include tracklet in a chain.
    dir_thresh : float
        Threshold for directionality to include tracklet in a chain.
    min_length : int
        Minimum combined tracklet length (rows) to form a valid chain.
    n_jobs : int
        Number of CPU cores to use (-1 = all).

    Returns
    -------
    pd.DataFrame
        Copy of input with updated:
        - 'tracklet_length'
        - 'unique_tracklet_id_final' (merged chains)
        - 'center_state_clean' (state 4 for chains)
    """
    tracks = tracks.copy()

    # Compute tracklet lengths
    tracklet_lengths = tracks.groupby("unique_tracklet_id_final").size()
    tracks["tracklet_length"] = tracks["unique_tracklet_id_final"].map(tracklet_lengths)

    # --- Step 1: chain detection per track ---
    def process_track(track_id, group):
        group = group.drop_duplicates("unique_tracklet_id_final").sort_values(
            "unique_tracklet_id_final"
        )
        chains = []
        run_ids = []
        run_length = 0
        prev_tid = None

        for row in group.itertuples():
            if prev_tid is not None and row.unique_tracklet_id_final != prev_tid + 1:
                if run_length >= min_length:
                    chains.append(run_ids.copy())
                run_ids = []
                run_length = 0

            # Include tracklet only if both alpha and directionality exceed thresholds
            if (row.alpha_final_tracklet > alpha_thresh) and (
                row.directionality_final_tracklet > dir_thresh
            ):
                run_ids.append(row.unique_tracklet_id_final)
                run_length += tracklet_lengths[row.unique_tracklet_id_final]
            else:
                if run_length >= min_length:
                    chains.append(run_ids.copy())
                run_ids = []
                run_length = 0

            prev_tid = row.unique_tracklet_id_final

        if run_length >= min_length:
            chains.append(run_ids.copy())

        return chains

    # --- Step 2: parallel chain detection ---
    chain_lists = Parallel(n_jobs=n_jobs)(
        delayed(process_track)(tid, group)
        for tid, group in tracks.groupby("unique_track_id_global")
    )
    chains = [chain for sublist in chain_lists for chain in sublist]

    # --- Step 3: assign state 4 for chains ---
    if "center_state_clean" not in tracks.columns:
        tracks["center_state_clean"] = None
    chain_tracklets = {tid for chain in chains for tid in chain}
    tracks.loc[
        tracks["unique_tracklet_id_final"].isin(chain_tracklets), "center_state_clean"
    ] = 4

    # --- Step 4: overwrite unique_tracklet_id_final with merged chains ---
    merged_mapping = {}
    new_id = 0
    for chain in chains:
        for tid in chain:
            merged_mapping[tid] = new_id
        new_id += 1
    # Assign new IDs for tracklets not in any chain
    for tid in tracks["unique_tracklet_id_final"].unique():
        if tid not in merged_mapping:
            merged_mapping[tid] = new_id
            new_id += 1

    tracks["unique_tracklet_id_final"] = tracks["unique_tracklet_id_final"].map(
        merged_mapping
    )

    # Reset to consecutive integers
    id_mapping = {
        old: new
        for new, old in enumerate(sorted(tracks["unique_tracklet_id_final"].unique()))
    }
    tracks["unique_tracklet_id_final"] = tracks["unique_tracklet_id_final"].map(
        id_mapping
    )

    return tracks


def reorder_center_states_by_diff(
    tracks,
    state_col="center_state_clean",
    inst_col="diff_coeff_final_tracklet",
    tracklet_col="unique_tracklet_id_final",
    keep_state_fixed=4,
):
    """
    Reorders center states 0–3 based on the mean of a given inst_diff column,
    leaving a specific state (default 4) unchanged.

    Parameters
    ----------
    tracks : pd.DataFrame
        DataFrame containing tracklet data with center state and inst_diff values.
    state_col : str
        Column name for hidden states (default: 'center_state_clean').
    inst_col : str
        Column name for inst_diff values (default: 'inst_diff_coeff_final_tracklet').
    tracklet_col : str
        Column identifying tracklets (default: 'unique_tracklet_id_final').
    keep_state_fixed : int
        State that should remain at the same label (default: 4).

    Returns
    -------
    pd.DataFrame
        Copy of input DataFrame with new column 'center_state_ordered'.
    """
    tracks = tracks.copy()

    # 1. Compute mean inst_diff per tracklet
    tracklet_means = (
        tracks.groupby(tracklet_col)[inst_col]
        .mean()
        .reset_index()
        .merge(tracks[[tracklet_col, state_col]].drop_duplicates(), on=tracklet_col)
    )

    # 2. Filter out the state to keep fixed
    tracklet_subset = tracklet_means[tracklet_means[state_col] != keep_state_fixed]

    # 3. Compute mean inst_diff per state (excluding fixed state)
    state_means = tracklet_subset.groupby(state_col)[inst_col].mean()
    ordered_states = state_means.sort_values().index.tolist()

    # 4. Create mapping for states 0–3
    state_mapping = {orig: new for new, orig in enumerate(ordered_states)}

    # 5. Keep fixed state as itself
    state_mapping[keep_state_fixed] = keep_state_fixed

    # 6. Map original states to new ordered states
    tracks["center_state_ordered"] = tracks[state_col].map(state_mapping).astype(int)

    return tracks
