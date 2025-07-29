import numpy as np

import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Plot sampled tracks, connections colored by hidden state when coordinates are still in a list
def plot_multiple_tracks_xy_list(track_ids, df, rows=4, cols=4):
    """
    Plots the given list of tracks in a grid layout using their coordinates from the DataFrame `df`.
    Colors each segment based on the predicted state for the corresponding window.

    Args:
        track_ids (list): List of unique track IDs to plot.
        df (pd.DataFrame): DataFrame containing track data.
        rows (int, optional): Number of rows in the grid. Default is 4.
        cols (int, optional): Number of columns in the grid. Default is 4.
    """

    # Set a fixed range for the axes
    fixed_range = 6  # Adjust this value as needed
    margin = 4  # Additional margin on each side of the axes

    num_tracks = len(track_ids)
    if rows * cols < num_tracks:
        print(
            f"Warning: The grid size ({rows * cols}) is smaller than the number of tracks ({num_tracks})."
        )

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5))
    axes = axes.flatten()  # Flatten the 2D array of axes for easier indexing

    # Define a colormap to differentiate between states
    cmap = cm.get_cmap("viridis", np.unique(df["predicted_state"]).size)

    for idx, track_id in enumerate(track_ids):
        if idx >= len(axes):
            print(f"Warning: Index {idx} is out of bounds for axes array.")
            break

        # Filter the DataFrame for the selected track ID
        selected_track = df[df["unique_track_id_global"] == track_id]

        # Check if the track ID exists in the DataFrame
        if selected_track.empty:
            print(f"No data found for track ID {track_id}")
            continue

        # Initialize lists to hold all x, y values, and states
        all_x = []
        all_y = []
        all_states = []

        # Unpack x, y coordinates, and predicted states from the lists
        for _, row in selected_track.iterrows():
            try:
                x_coords = np.fromstring(row["x"].strip("[]"), sep=" ")
                y_coords = np.fromstring(row["y"].strip("[]"), sep=" ")
                states = row["predicted_state"]  # Get the state for the current window
            except ValueError:
                print(f"Error parsing coordinates for track ID {track_id}")
                continue

            # Filter out NaN values
            valid_indices = ~np.isnan(x_coords) & ~np.isnan(y_coords)
            x_coords = x_coords[valid_indices]
            y_coords = y_coords[valid_indices]

            # Avoid unnecessary connections by only extending if there are valid points
            if len(x_coords) > 0 and len(y_coords) > 0:
                all_x.append(x_coords)
                all_y.append(y_coords)
                all_states.append(states)

        # Plot the coordinates on the corresponding subplot as continuous line segments
        ax = axes[idx]

        # Iterate through each segment and plot with corresponding state color
        for i in range(len(all_x) - 1):
            ax.plot(
                [all_x[i], all_x[i + 1]],
                [all_y[i], all_y[i + 1]],
                color=cmap(all_states[i]),
                marker="o",
                linestyle="-",
                markersize=3,
            )

        # Set plot labels and title
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend([f"Track ID {track_id}"])
        ax.grid(True)

        # Set the same x and y axis limits centered around the data
        x_center = np.nanmean(np.concatenate(all_x))
        y_center = np.nanmean(np.concatenate(all_y))

        x_min = x_center - fixed_range - margin
        x_max = x_center + fixed_range + margin
        y_min = y_center - fixed_range - margin
        y_max = y_center + fixed_range + margin

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        # Invert the y-axis to be compatible with the movies
        ax.invert_yaxis()

    # Hide any unused subplots
    for ax in axes[len(track_ids) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # Plot sampled tracks, x,y coordinates and connections colored by hidden state window center


def plot_multiple_tracks_xy_unpacked(track_ids, df, rows=4, cols=4):
    """
    Plots the given list of tracks in a grid layout using their coordinates from the DataFrame `df`.
    Colors each segment based on the center state for the corresponding window.

    Args:
        track_ids (list): List of unique track IDs to plot.
        df (pd.DataFrame): DataFrame containing track data.
        rows (int, optional): Number of rows in the grid. Default is 4.
        cols (int, optional): Number of columns in the grid. Default is 4.
    """

    # Set a fixed range for the axes
    fixed_range = 6  # Adjust this value as needed
    margin = 6  # Additional margin on each side of the axes

    num_tracks = len(track_ids)
    if rows * cols < num_tracks:
        print(
            f"Warning: The grid size ({rows * cols}) is smaller than the number of tracks ({num_tracks})."
        )

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5))
    axes = axes.flatten()  # Flatten the 2D array of axes for easier indexing

    # Define a colormap to differentiate between states
    cmap = cm.get_cmap("viridis", np.unique(df["center_state_clean"]).size)

    for idx, track_id in enumerate(track_ids):
        if idx >= len(axes):
            print(f"Warning: Index {idx} is out of bounds for axes array.")
            break

        # Filter the DataFrame for the selected track ID
        selected_track = df[df["unique_track_id_global"] == track_id]

        # Check if the track ID exists in the DataFrame
        if selected_track.empty:
            print(f"No data found for track ID {track_id}")
            continue

        # Initialize lists to hold all x, y values, and states
        all_x = selected_track["x"].values
        all_y = selected_track["y"].values
        all_states = selected_track["center_state_clean"].values

        # Plot the coordinates on the corresponding subplot as continuous line segments
        ax = axes[idx]

        # Iterate through each segment and plot with corresponding state color
        for i in range(len(all_x) - 1):
            ax.plot(
                [all_x[i], all_x[i + 1]],
                [all_y[i], all_y[i + 1]],
                color=cmap(all_states[i]),
                marker="o",
                linestyle="-",
                markersize=3,
            )

        # Set plot labels and title
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend([f"Track ID {track_id}"])
        ax.grid(True)

        # Set the same x and y axis limits centered around the data
        x_center = np.nanmean(all_x)
        y_center = np.nanmean(all_y)

        x_min = x_center - fixed_range - margin
        x_max = x_center + fixed_range + margin
        y_min = y_center - fixed_range - margin
        y_max = y_center + fixed_range + margin

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        # Invert the y-axis to be compatible with the movies
        ax.invert_yaxis()

    # Hide any unused subplots
    for ax in axes[len(track_ids) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def plot_directed_tracklets(
    tracks, selected_tracklets, rows=10, cols=8, margin_factor=0.6, figsize=(24, 18)
):
    """
    Plot a set of selected tracklets in individual subplots with normalized coordinates
    and consistent axis limits.

    Parameters
    ----------
    tracks : pd.DataFrame
        DataFrame containing columns 'x', 'y', and 'unique_tracklet_id_final'.
    selected_tracklets : list-like
        List or Index of tracklet IDs to plot.
    rows : int
        Number of subplot rows.
    cols : int
        Number of subplot columns.
    margin_factor : float
        Margin around each tracklet in plot space.
    figsize : tuple
        Size of the entire figure.
    """
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = axes.flatten()

    # Determine global max range for normalization
    x_max_range = 0
    y_max_range = 0

    for tracklet_id in selected_tracklets:
        tracklet_data = tracks[tracks["unique_tracklet_id_final"] == tracklet_id]
        x_range = tracklet_data["x"].max() - tracklet_data["x"].min()
        y_range = tracklet_data["y"].max() - tracklet_data["y"].min()
        x_max_range = max(x_max_range, x_range)
        y_max_range = max(y_max_range, y_range)

    for ax, tracklet_id in zip(axes, selected_tracklets):
        tracklet_data = tracks[tracks["unique_tracklet_id_final"] == tracklet_id]

        x_min = tracklet_data["x"].min()
        y_min = tracklet_data["y"].min()
        x_rel = (tracklet_data["x"] - x_min) / x_max_range
        y_rel = (tracklet_data["y"] - y_min) / y_max_range

        x_center = np.mean(x_rel)
        y_center = np.mean(y_rel)
        x_margin = (1 - x_max_range / x_max_range) * margin_factor
        y_margin = (1 - y_max_range / y_max_range) * margin_factor

        ax.plot(x_rel, y_rel, marker="o", markersize=3)
        ax.set_title(f"Tracklet {tracklet_id}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(x_center - 0.5 - x_margin, x_center + 0.5 + x_margin)
        ax.set_ylim(y_center - 0.5 - y_margin, y_center + 0.5 + y_margin)
        ax.set_aspect("equal", "box")
        ax.grid(True)

    # Remove unused axes
    for ax in axes[len(selected_tracklets) :]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
