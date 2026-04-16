"""
- Does logistic regression with different kinds of regularization on the 26 PIK3CA embedding vectors
    - Meaningless right now because we don't have actual labels
- Makes a t-SNE plot without labels
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_and_scale_data(file_path):
    df = pd.read_csv(file_path)
    patient_ids = df['patient_id']
    X = df.drop(columns=['patient_id']).values  # X is a 26 by 1536 matrix
    scaler = StandardScaler() # scales to mean=0 and variance=1
    X_scaled = scaler.fit_transform(X)
    print(f"Loaded and scaled {X_scaled.shape[0]} embedding vectors, each with {X_scaled.shape[1]} dimensions")
    return patient_ids, X_scaled

def tSNE(X_scaled):
    N = X_scaled.shape[0]
    perplexity = min(50,N//3)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=123, init='pca') # needs low perplexity because n=26
    X_embedded = tsne.fit_transform(X_scaled)
    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=X_embedded[:, 0], y=X_embedded[:, 1])
    plt.title(f"t-SNE of PIK3CA Embeddings (N={N}, perplexity={perplexity})")
    plt.show()

def logistic_regression(X_scaled):
    N = X_scaled.shape[0]
    y = np.random.randint(0, 2, size=N) # make up some random meaningless labels only for testing purposes
    loo = LeaveOneOut()

    print("Logistic regression without regularization (will probably overfit)")
    model_none = LogisticRegression(penalty=None, solver='lbfgs')
    scores_none = cross_val_score(model_none, X_scaled, y, cv=loo)
    print(f"No Reg Accuracy: {scores_none.mean():.2f}")

    print("Logistic regression with L1 regularization (lasso)")
    model_l1 = LogisticRegression(penalty='l1', solver='liblinear', C=0.1)
    scores_l1 = cross_val_score(model_l1, X_scaled, y, cv=loo)
    print(f"L1 Reg Accuracy: {scores_l1.mean():.2f}")

    print("logistic regression with L2 regularization (ridge)")
    model_l2 = LogisticRegression(penalty='l2', solver='liblinear', C=0.1)
    scores_l2 = cross_val_score(model_l2, X_scaled, y, cv=loo)
    print(f"L2 Reg Accuracy: {scores_l2.mean():.2f}")

def main():
    project_root = Path(__file__).resolve().parent.parent # might need to fix if file is moved
    data_file_path = project_root/"data"/"processed"/"embeddings_task3"/"PIK3CA"/"all_slide_embeddings.csv"
    if not data_file_path.exists():
        print(f"Couldn't find path: {data_file_path}")
        return
    
    patient_ids, X_scaled = load_and_scale_data(data_file_path)
    logistic_regression(X_scaled)
    tSNE(X_scaled)

if __name__ == "__main__":
    main()