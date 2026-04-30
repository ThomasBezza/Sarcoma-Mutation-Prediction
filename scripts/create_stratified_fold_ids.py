"""
- Code for task 5: creating stratified folds
- Adds columns with fold_5_id to the all_slide_embeddings
    - Values are from 0 to 4
    - Keeps folds consistent so experiments are comparable
"""

import pandas as pd
from sklearn.model_selection import KFold
from pathlib import Path

def add_patient_folds_to_csvs(base_path, genes):
    for gene in genes:
        file_path = base_path / gene / "all_slide_embeddings.csv"
        
        if file_path.exists():
            df = pd.read_csv(file_path)
            
            # all patients are unique within the data set for a specific mutation
            unique_patients = sorted(df['patient_id'].unique())
            
            # using KFold here since we are only looking at positives (one class)
            kf = KFold(n_splits=5, shuffle=True, random_state=123)
            
            patient_to_fold = {}
            for fold_idx, (_, test_idx) in enumerate(kf.split(unique_patients)):
                for i in test_idx:
                    patient_to_fold[unique_patients[i]] = fold_idx
            
            # add the column
            df['fold_5_id'] = df['patient_id'].map(patient_to_fold)
            
            output_path = file_path.with_name("all_slide_embeddings_with_folds.csv")
            df.to_csv(output_path, index=False)
            
            print(f"Added fold_5_id to {gene}: {len(df)} rows.")
        else:
            print(f"Could not find {file_path}")

if __name__ == "__main__":
    script_path = Path(__file__).resolve()
    project_root = script_path.parent.parent
    data_path = project_root / "data" / "processed" / "embeddings_task3"

    # might want to add WT later if it's the same format
    # or maybe PIK3CA_WT, NTRK3_WT, TP53_WT if we have 6 csvs.
    # or i'd have to adapt this to properly stratify if we have WTs with positives together in any way (3 csvs or 1 big csv)
    genes_list = ['PIK3CA', 'NTRK3', 'TP53', 'TP53_WT']
    
    add_patient_folds_to_csvs(data_path, genes_list)