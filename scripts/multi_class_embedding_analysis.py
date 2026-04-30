"""
- Does logistic regression with different kinds of regularization on different sets of mutation positive embeddings
- Makes a t-SNE plot colored by mutation type
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path


def load_combined_data(genes, base_path):
    all_dfs = []
    
    for gene in genes:
        file_path = base_path / gene / "all_slide_embeddings.csv"
        if file_path.exists():
            df = pd.read_csv(file_path)
            df['gene_label'] = gene  # add a new column saying which gene
            all_dfs.append(df)
            print(f"Loaded {len(df)} samples for {gene}")
        else:
            print(f"Warning: Could not find data for {gene} at {file_path}")

    combined_df = pd.concat(all_dfs, ignore_index=True)
    
    patient_ids = combined_df['patient_id']
    y_str = combined_df['gene_label']
    X = combined_df.drop(columns=['patient_id', 'gene_label']).values
    
    # turn gene names into numbers 0, 1, 2
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, y_str, le.classes_

def plot_combined_tsne(X_scaled, y_str, genes_list):
    print("Running t-SNE on combined data...")
    n_samples = X_scaled.shape[0]

    # adjust perplexity based on the total number of samples
    perp = min(30, n_samples // 3)
    
    tsne = TSNE(n_components=2, perplexity=perp, random_state=123, init='pca')
    X_embedded = tsne.fit_transform(X_scaled)
    
    plt.figure(figsize=(12, 8))
    sns.scatterplot(x=X_embedded[:, 0], y=X_embedded[:, 1], hue=y_str, s=60)
    plt.title(f"t-SNE: Combined Embeddings by Gene Mutation (N={n_samples})")
    plt.legend(title="Gene")
    plt.show()

def run_multiclass_logistic(X_scaled, y):
    print(f"\n--- Multiclass Classification Analysis ({len(np.unique(y))} classes) ---")

    # loo = LeaveOneOut() # i think this is actually too slow for CPU!
    # model = LogisticRegression(penalty='l2', solver='lbfgs', max_iter=1000)

    cv_type = 5
    model = LogisticRegression(
        penalty='l2', 
        solver='lbfgs', 
        max_iter=500,
        class_weight='balanced',
        # n_jobs=-1 # fast?
    )

    print(f"Running {cv_type}-Fold Cross Validation...")
    scores = cross_val_score(model, X_scaled, y, cv=cv_type)
    
    print(f"Mean Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.2f})")

def main():
    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent 
    base_data_path = project_root / "data" / "processed" / "embeddings_task3"
    
    # if you include all 3 mutations, it does poorly probably because there's so much TP53
    # without it, it still does poorly actually
    genes_to_analyze = ['PIK3CA', 'NTRK3', 'TP53']
    
    X_scaled, y, y_str, class_names = load_combined_data(genes_to_analyze, base_data_path)
    
    print(f"\nTotal dataset size: {X_scaled.shape}")
    


    plot_combined_tsne(X_scaled, y_str, genes_to_analyze)
    
    run_multiclass_logistic(X_scaled, y)

if __name__ == "__main__":
    main()