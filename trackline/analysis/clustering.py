import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import ast
import json
from tqdm import tqdm

from collections import Counter
from itertools import groupby

import igraph as ig
import leidenalg
import umap.umap_ as umap
import umap

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


# --- Helper functions ---


def aggregate_by_track(df, track_col="unique_track_id_global", exclude_cols=None):
    exclude_cols = exclude_cols or []
    agg_dict = {
        col: (lambda x: list(x))
        for col in df.columns
        if col not in exclude_cols + [track_col]
    }

    # For excluded columns, just take the first value
    for col in exclude_cols:
        if col in df.columns:
            agg_dict[col] = "first"

    aggregated = df.groupby(track_col).agg(agg_dict).reset_index()
    return aggregated


def collapse(seq):
    """Collapse consecutive duplicates and convert to int."""
    return [int(k) for k, _ in groupby(seq)]


def parse_nested_string_list(val):
    """
    Convert outer list where each element might be a string representation of a list,
    into a nested list of floats.
    """
    if val is None:
        return []
    # ensure outer list
    if not isinstance(val, (list, tuple, np.ndarray)):
        val = [val]

    out = []
    for elem in val:
        if elem is None:
            out.append([])
            continue
        # if elem is a string representation of a list
        if isinstance(elem, str):
            try:
                parsed = ast.literal_eval(elem)
            except Exception:
                out.append([])
                continue
            elem = parsed
        # now elem should be list-like or a single number
        if isinstance(elem, (list, tuple, np.ndarray)):
            out.append([float(x) for x in elem if x is not None])
        else:
            try:
                out.append([float(elem)])
            except Exception:
                out.append([])
    return out


def safe_mean(x):
    # Drop None and nan values in the list before computing mean
    if isinstance(x, list):
        vals = [
            v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))
        ]
        return np.mean(vals) if vals else np.nan
    else:
        return x


def safe_mode(lst_of_vals):
    flat = []
    for item in lst_of_vals:
        if isinstance(item, (list, np.ndarray)):
            flat.extend([v for v in item if v not in [None, ""]])
        elif item not in [None, ""]:
            flat.append(item)
    if not flat:
        return np.nan
    vals, counts = np.unique(flat, return_counts=True)
    return vals[np.argmax(counts)]


def ndarray_to_list_recursive(x):
    """Recursively convert ndarrays and NumPy scalars to Python lists/scalars."""
    if isinstance(x, np.ndarray):
        return [ndarray_to_list_recursive(v) for v in x]
    elif isinstance(x, list):
        return [ndarray_to_list_recursive(v) for v in x]
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()  # convert NumPy scalar to Python scalar
    else:
        return x


def ensure_list(x):
    if isinstance(x, str):
        try:
            x_eval = eval(x)
            if isinstance(x_eval, (list, np.ndarray)):
                return list(x_eval)
            return [x_eval]
        except:
            return [x]  # fallback for strings that are not eval-able
    elif isinstance(x, (list, np.ndarray)):
        return list(x)
    elif pd.isna(x):
        return []
    else:
        return [x]


def to_json_safe(x):
    """Convert arrays/lists to JSON strings; leave Python scalars as-is; handle NaN."""
    # Handle NaN for floats
    if isinstance(x, float) and np.isnan(x):
        return None
    # Convert arrays/NumPy scalars recursively
    x_conv = ndarray_to_list_recursive(x)
    # If it's a list, convert to JSON string
    if isinstance(x_conv, list):
        return json.dumps(x_conv)
    else:
        return x_conv  # leave scalars as-is


# --- Main functions ---


def get_ngrams(seq, n=2):
    """Return list of n-grams for a collapsed sequence with duplicates preserved.

    - If len(seq) == 0 -> empty list.
    - If len(seq) == 1 -> fabricate a single n-gram (repeated element) (you can change to produce multiple if desired).
    - If 1 < len(seq) < n -> empty list (no artificial n-grams).
    - Otherwise return overlapping n-grams as a list (duplicates allowed).
    """
    seq = list(seq)
    if len(seq) == 0:
        return []
    if len(seq) == 1:
        # single-element sequence -> produce one n-gram (e.g. (x,x) for n=2)
        return [tuple([seq[0]] * n)]
    if len(seq) < n:
        return []
    return [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]


def generate_bigrams(seq):
    """Return a list of bigrams (tuples). If seq has length 1, generate artificial bigram."""
    if len(seq) == 1:
        return [(seq[0], seq[0])]
    return list(zip(seq, seq[1:]))


def knn_leiden_umap(X_weighted, k: int, resolution: float, umap_min_dist: float = 0.3):
    """
    Compute KNN, Leiden clustering, and UMAP embedding for tracks.

    Returns
    -------
    cluster_labels : np.ndarray
        Leiden cluster assignments per track
    embedding : np.ndarray
        UMAP embedding
    knn_indices : np.ndarray
        Neighbor indices from KNN
    knn_distances : np.ndarray
        Neighbor distances from KNN
    edges : list of tuples
        Edge list for adjacency
    weights : list of floats
        Edge weights (similarities)
    """

    # Step 1: compute KNN graph
    print("Building KNN graph...")
    nn = NearestNeighbors(
        n_neighbors=k + 1, metric="jaccard", algorithm="auto", n_jobs=-1
    )
    nn.fit(X_weighted)
    knn_distances, knn_indices = nn.kneighbors(X_weighted)
    knn_indices = knn_indices[:, 1:]  # remove self
    knn_distances = knn_distances[:, 1:]

    # Step 2: build igraph and run Leiden clustering
    print("Clustering with Leiden...")
    edges = []
    weights = []
    for i in range(knn_indices.shape[0]):
        for j, d in zip(knn_indices[i], knn_distances[i]):
            edges.append((i, j))
            weights.append(np.exp(-d))  # similarity
    g = ig.Graph(edges=edges, directed=False)
    g.es["weight"] = weights
    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
    )
    cluster_labels = np.array(partition.membership)

    # Step 3: compute UMAP embedding
    print("Computing UMAP embedding...")
    reducer = umap.UMAP(
        n_neighbors=k, metric="jaccard", min_dist=umap_min_dist, random_state=42
    )
    embedding = reducer.fit_transform(X_weighted)

    return cluster_labels, embedding, knn_indices, knn_distances, edges, weights


def plot_embedding(embedding, cluster_labels, title="UMAP + Leiden clusters"):
    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=cluster_labels,
        cmap="tab20",
        s=10,
        alpha=0.7,
    )
    plt.colorbar(scatter, label="Cluster")
    plt.title(title)
    plt.show()


def aggregate_tracks_by_leiden(full_tracks, leiden_col="leiden"):
    """
    Aggregate all tracks by `leiden` into pseudo-tracks.
    For each column (except `leiden`), produce a list of the original row values.
      - If a cell was a list, the result will be a list of lists.
      - If a cell was a scalar, the result will be a list of scalars.
    The returned DataFrame has one row per leiden and a scalar `leiden` column.
    """
    if leiden_col not in full_tracks.columns:
        raise KeyError(f"Column '{leiden_col}' not found in DataFrame")

    # Group and collect per-row values into Python lists — preserves inner lists
    grouped = (
        full_tracks.groupby(leiden_col, sort=True, dropna=False)
        .agg(lambda s: s.tolist())
        .reset_index()
    )

    return grouped


def compute_X_weighted_groups(
    tracks_groups, di_grams_col="di_grams", counts_col="di_gram_counts"
):
    """
    Compute weighted bigram frequency vectors per Leiden cluster (group level),
    append per-group bigram lists and their normalized weights to the input DataFrame,
    and return both the enriched DataFrame and the feature matrix.

    Parameters
    ----------
    tracks_groups : pd.DataFrame
        Aggregated DataFrame where each row is one Leiden cluster.
        Must contain columns `di_grams_col` (list of lists of bigrams)
        and `counts_col` (list of dicts mapping bigram→count).

    Returns
    -------
    tracks_groups_enriched : pd.DataFrame
        Original DataFrame with added columns:
        - 'di_grams_all'   : list of unique bigrams per Leiden cluster
        - 'di_gram_weights': normalized weights (sum to 1) matching the above order
    X_weighted_groups : np.ndarray
        Cluster-level bigram frequency matrix (n_groups × n_unique_bigrams)
    all_bigrams : list
        Sorted list of all unique bigrams across the dataset (column order for X_weighted_groups)
    """

    # --- 1. Collect all unique bigrams across all clusters ---
    all_bigrams = set()
    for group_di_grams in tracks_groups[di_grams_col]:
        for track_di_grams in group_di_grams:
            all_bigrams.update(track_di_grams)

    all_bigrams = sorted(all_bigrams)
    bigram_to_idx = {bg: i for i, bg in enumerate(all_bigrams)}
    n_bigrams = len(all_bigrams)
    n_groups = len(tracks_groups)

    # --- 2. Initialize output structures ---
    X_weighted_groups = np.zeros((n_groups, n_bigrams), dtype=float)
    di_grams_all_list = []
    di_gram_weights_list = []

    # --- 3. Aggregate counts and compute normalized weights ---
    for _, row in tracks_groups.iterrows():
        total_counts = Counter()
        track_counts_list = row[counts_col]

        # Aggregate all bigram counts for this cluster
        for track_counts in track_counts_list:
            total_counts.update(track_counts)

        total_sum = sum(total_counts.values())

        if total_sum == 0:
            di_grams_all_list.append([])
            di_gram_weights_list.append([])
            continue

        # Normalized weights
        di_grams_sorted = sorted(total_counts.keys())
        weights = [total_counts[bg] / total_sum for bg in di_grams_sorted]

        # Save for DataFrame columns
        di_grams_all_list.append(di_grams_sorted)
        di_gram_weights_list.append(weights)

        # Also fill into feature matrix
        for bg, w in zip(di_grams_sorted, weights):
            X_weighted_groups[_, bigram_to_idx[bg]] = w

    # --- 4. Add results to DataFrame ---
    tracks_groups = tracks_groups.copy()
    tracks_groups["di_grams_all"] = di_grams_all_list
    tracks_groups["di_gram_weights"] = di_gram_weights_list

    # --- 5. Sanity check ---
    row_sums = X_weighted_groups.sum(axis=1)
    non_empty = row_sums > 0
    assert np.allclose(
        row_sums[non_empty], 1, atol=1e-6
    ), "Normalization issue: rows should sum to 1"

    print(
        f"Created weighted bigram matrix of shape {X_weighted_groups.shape} (groups × bigrams)"
    )
    print(f"Appended 'di_grams_all' and 'di_gram_weights' to tracks_groups.")

    return tracks_groups, X_weighted_groups, all_bigrams


def hierarchical_clustering_pipeline(
    X: np.ndarray,
    max_clusters: int,
    method: str = "ward",
    metric: str = "euclidean",
    dendro_colors: bool = True,
):
    """
    Perform hierarchical clustering on X, cut the dendrogram to get cluster labels,
    and plot the dendrogram.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Feature matrix for clustering.
    max_clusters : int
        Number of clusters to extract.
    method : str, default='ward'
        Linkage method ('ward', 'average', 'complete', etc.)
    metric : str, default='euclidean'
        Distance metric used for linkage.
    dendro_colors : bool, default=True
        Whether to color dendrogram branches.

    Returns
    -------
    cluster_labels : ndarray
        Cluster labels from cutting the dendrogram.
    Z : linkage matrix
        Linkage matrix used for generating the dendrogram.
    """

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Compute linkage matrix
    Z = linkage(X_scaled, method=method, metric=metric)

    # Extract flat clusters
    cluster_labels = fcluster(Z, t=max_clusters, criterion="maxclust")

    # -----------------------
    # Safe dendrogram kwargs
    # -----------------------
    if dendro_colors:
        dendro_kwargs = dict(
            color_threshold=None,  # let SciPy color clusters
            above_threshold_color="black",  # must be a valid color
        )
    else:
        dendro_kwargs = dict(color_threshold=0, above_threshold_color="black")

    # Plot dendrogram
    plt.figure(figsize=(12, 5))
    dendrogram(Z, **dendro_kwargs)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.show()

    return cluster_labels, Z
