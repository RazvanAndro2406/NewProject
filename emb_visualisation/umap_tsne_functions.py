from cuml.manifold import UMAP, TSNE
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from NewProject.utils.emb_labels import align_embeddings_with_labels, read_embeddings_dataset

def generate_umap_plot(embedding_path, labels_path, n_neighbors=15, n_components=2, min_dist=0.1, metric='cosine'):
    """
    computes UMAP on the GPU, and plots the first 2 dimensions.
    """
    print(f"Processing: {embedding_path} with {labels_path}")
    
    aligned_df = align_embeddings_with_labels(embedding_path, labels_path)
    
    features = aligned_df.drop(columns=['date', 'label']).values
    labels = aligned_df['label'].values
    
    print(f"(n_neighbors={n_neighbors}, n_components={n_components}, min_dist={min_dist})...")
    reducer = UMAP(
        n_components=n_components, 
        metric=metric, 
        n_neighbors=n_neighbors, 
        min_dist=min_dist,
        random_state=42 
    )
    
    embedding_reduced = reducer.fit_transform(features)
    
    plt.figure(figsize=(12, 10))
    
    scatter = plt.scatter(
        embedding_reduced[:, 0], 
        embedding_reduced[:, 1], 
        c=labels,           
        cmap='coolwarm',    
        s=1,                
        alpha=0.5           
    )
    
    file_name = embedding_path.split('/')[-1].split('\\')[-1]
    
    plt.title(f"GPU UMAP: {file_name}")
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.legend(handles=scatter.legend_elements()[0], labels=['Class 0', 'Class 1'])
    
    plt.show()

def generate_umap_plot_generalized(
    df_embeddings,
    df_labels,
    n_neighbors=15,
    n_components=2,
    min_dist=0.1,
    metric="cosine",
    title="GPU UMAP",
):
    """
    Computes UMAP on the GPU from DataFrames and plots the first 2 dimensions.
    df_embeddings should have the header feat_0,feat_1,...feat_n
    df_labels should have the header label 
    """
    # Select only numeric feature columns in case metadata columns (e.g., PatientID, split) are present
    feature_cols = [c for c in df_embeddings.columns if c.startswith("feat_")]
    if feature_cols:
        features = df_embeddings[feature_cols].to_numpy(dtype=np.float32)
    else:
        meta_cols = [c for c in ["date", "label", "split", "PatientID", "volume_mm3"] if c in df_embeddings.columns]
        features = df_embeddings.drop(columns=meta_cols).to_numpy(dtype=np.float32)

    # Extract 1D label array whether df_labels is a DataFrame, Series, or ndarray
    if isinstance(df_labels, pd.DataFrame):
        labels = df_labels["label"].to_numpy() if "label" in df_labels.columns else df_labels.iloc[:, 0].to_numpy()
    elif isinstance(df_labels, pd.Series):
        labels = df_labels.to_numpy()
    else:
        labels = np.asarray(df_labels)

    assert len(features) == len(labels), (
        f"Row mismatch: df_embeddings has {len(features)} rows, df_labels has {len(labels)} rows."
    )

    print(f"Running GPU UMAP on {features.shape} (n_neighbors={n_neighbors}, n_components={n_components}, min_dist={min_dist})...")
    reducer = UMAP(
        n_components=n_components,
        metric=metric,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
    )

    embedding_reduced = reducer.fit_transform(features)

    # Ensure numpy array for matplotlib in case cuML returns a cupy/cudf object
    if hasattr(embedding_reduced, "get"):
        embedding_reduced = embedding_reduced.get()
    else:
        embedding_reduced = np.asarray(embedding_reduced)

    plt.figure(figsize=(12, 10))

    scatter = plt.scatter(
        embedding_reduced[:, 0],
        embedding_reduced[:, 1],
        c=labels,
        cmap="coolwarm",
        s=15,
        alpha=0.7,
    )

    plt.title(title)
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.legend(handles=scatter.legend_elements()[0], labels=["Class 0", "Class 1"])

    plt.show()

def generate_cohort_umap_plot(
    df,
    n_neighbors=15,
    n_components=2,
    min_dist=0.1,
    metric="cosine",
    title="GPU UMAP: All Cohorts & EGFR Labels",
):
    """
    Computes GPU UMAP on a combined DataFrame containing 'split', 'label',
    and 'feat_*' columns, plotting all 6 (split x label) groups.
    """
    feature_cols = [c for c in df.columns if c.startswith("feat_")]
    if not feature_cols:
        meta_cols = [c for c in ["date", "label", "split", "PatientID", "volume_mm3"] if c in df.columns]
        feature_cols = [c for c in df.columns if c not in meta_cols]

    features = df[feature_cols].to_numpy(dtype=np.float32)

    print(f"Running GPU UMAP on {features.shape} (n_neighbors={n_neighbors}, min_dist={min_dist})...")
    reducer = UMAP(
        n_components=n_components,
        metric=metric,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
    )

    embedding_reduced = reducer.fit_transform(features)
    if hasattr(embedding_reduced, "get"):
        embedding_reduced = embedding_reduced.get()
    else:
        embedding_reduced = np.asarray(embedding_reduced)

    # 6 distinct styles: (split, label) -> (display_name, color, marker, size, alpha)
    # Ordered so larger sets plot first and smaller sets sit clearly on top
    group_styles = [
        ("train",     0, "Train - EGFR 0",     "#6baed6", "o", 14, 0.45),
        ("train",     1, "Train - EGFR 1",     "#08519c", "^", 20, 0.65),
        ("val",       0, "Val - EGFR 0",       "#fdae6b", "o", 22, 0.70),
        ("val",       1, "Val - EGFR 1",       "#d94801", "^", 30, 0.85),
        ("ext_fmcib", 0, "Ext FMCIB - EGFR 0", "#fb6a4a", "o", 32, 0.85),
        ("ext_fmcib", 1, "Ext FMCIB - EGFR 1", "#99000d", "^", 42, 0.95),
    ]

    plt.figure(figsize=(13, 10))

    for split_name, lbl, legend_label, color, marker, size, alpha in group_styles:
        mask = (df["split"] == split_name) & (df["label"] == lbl)
        if not mask.any():
            continue

        pts = embedding_reduced[mask.to_numpy()]
        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            c=color,
            marker=marker,
            s=size,
            alpha=alpha,
            edgecolors="none",
            label=f"{legend_label} (n={mask.sum()})",
        )

    plt.title(title)
    plt.xlabel("UMAP Dimension 1")
    plt.ylabel("UMAP Dimension 2")
    plt.legend(frameon=True, markerscale=1.4, loc="best")
    plt.tight_layout()
    plt.show()
    
def generate_tsne_plot(embedding_path, labels_path, perplexity=30, n_components=2, metric='cosine'):
    """
    Computes t-SNE on the GPU, and plots the 2 dimensions.
    """
    print(f"Processing: {embedding_path} with {labels_path}")
    
    aligned_df = align_embeddings_with_labels(embedding_path, labels_path)
    features = aligned_df.drop(columns=['date', 'label']).values
    labels = aligned_df['label'].values
    
    print(f"(perplexity={perplexity}, metric={metric}, n_components={n_components})...")

    tsne = TSNE(
        n_components=n_components, 
        perplexity=perplexity,
        metric=metric,
        init='pca',                # Uses PCA to stabilize global structure
        learning_rate_method='adaptive', # cuML handles learning rate automatically 
        random_state=42
    )
    
    embedding_reduced = tsne.fit_transform(features)
    
    plt.figure(figsize=(12, 10))
    
    scatter = plt.scatter(
        embedding_reduced[:, 0], 
        embedding_reduced[:, 1], 
        c=labels,           
        cmap='coolwarm',    
        s=1,                
        alpha=0.5           
    )
    
    file_name = embedding_path.split('/')[-1].split('\\')[-1]
    
    plt.title(f"GPU t-SNE: {file_name}")
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.legend(handles=scatter.legend_elements()[0], labels=['Class 0', 'Class 1'])
    
    plt.show()