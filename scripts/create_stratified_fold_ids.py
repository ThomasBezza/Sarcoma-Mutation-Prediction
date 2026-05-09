"""
- Task 5: Create stratified 5-Fold patient fold ids
- Creates 8 mutational profile buckets to balance 3 independent binary tasks.
    - Every combination of the 3 mutations (2^3 = 8)
        - Note that, as it is now, the negative-negative-negative profile will only have data from TP53_WT (it's mutually exclusive with all mutant sets)
- When doing Task 6, use consistent numbering across CSVs to produce each of 5 groups
"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold
from pathlib import Path

def create_stratified_folds(data_path, core_gene_sets = ['TP53', 'PIK3CA', 'NTRK3'], mutually_exclusive_gene_sets = ['TP53_WT']):
    patient_data = {}
    patient_to_exclusive_folder = {}

    # in the future we might have more mutually_exclusive_gene_sets that are mutually exclusive with all other mutually_exclusive_gene_sets and all core_gene_sets
    all_folders = core_gene_sets + mutually_exclusive_gene_sets
    
    for folder in all_folders:
        file_path = data_path / folder / "all_slide_embeddings.csv"
        if file_path.exists():
            df = pd.read_csv(file_path)
            u_patients = df['patient_id'].unique()
            
            for p_id in u_patients:
                if p_id not in patient_data:
                    patient_data[p_id] = set()
                
                # if in a mutation folder, add that gene to their profile
                if folder in core_gene_sets:
                    patient_data[p_id].add(folder)
                else:
                    # track which mutually exclusive folder they belong to
                    patient_to_exclusive_folder[p_id] = folder

    # make rows
    rows = []
    for p_id, muts in patient_data.items():
        if not muts:
            bucket = patient_to_exclusive_folder.get(p_id, "Unknown_WT") # this negative-negative-negative does not exist outside of the specifically designated 
        else:
            # sort to ensure "TP53_PIK3CA" and "PIK3CA_TP53" are recognized as the same
            bucket = "_".join(sorted(list(muts)))
        rows.append({'patient_id': p_id, 'bucket': bucket})

    df_master = pd.DataFrame(rows)
    
    df_master['bucket'] = df_master['bucket'].replace('NTRK3_PIK3CA_TP53', 'PIK3CA_TP53')

    print('for example, \"NTRK3_TP53\" means the set of all patients who are positive for NTRK3 and positive for TP53 but negative for PIK3CA')
    print(df_master['bucket'].value_counts())

    # stratify, shuffling with fixed random seed 123 
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    df_master['fold_5_id'] = -1

    for fold_idx, (_, test_idx) in enumerate(skf.split(df_master, df_master['bucket'])):
        df_master.loc[test_idx, 'fold_5_id'] = fold_idx

    patient_to_fold = dict(zip(df_master['patient_id'], df_master['fold_5_id']))

    # save fold IDs to new CSV that's just the original CSV with an extra column (and "_with_folds" on its name)
    for folder in all_folders:
        file_path = data_path / folder / "all_slide_embeddings.csv"
        if file_path.exists():
            df_emb = pd.read_csv(file_path)
            df_emb['fold_5_id'] = df_emb['patient_id'].map(patient_to_fold)

            output_path = file_path.with_name("all_slide_embeddings_with_folds.csv")
            df_emb.to_csv(output_path, index=False)
            print(f"Updated: {output_path}")

if __name__ == "__main__":
    create_stratified_folds(Path("data/processed/embeddings_task3_without_LongNet"))
    create_stratified_folds(Path("data/processed/embeddings_task3_using_LongNet"))