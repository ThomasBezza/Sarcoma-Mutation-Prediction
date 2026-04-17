"""
- Code for task 5: creating stratified folds
- Adds columns with fold_id numbers from 0 to 4 (keeps folds consistent so experiments are comparable)
- Creates MOCK labels to test infrastructure before gene data is complete
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from pathlib import Path

def create_stratified_folds(input_csv_path, target_col, num_folds=[5, 10]):
    """
    Takes in a CSV file that already has mutation labels,
    adds fold assignment columns,
    and saves it as a new file with '_with_folds' suffix.
    """
    if not input_csv_path.exists():
        print(f"Error: {input_csv_path} does not exist.")
        return

    df = pd.read_csv(input_csv_path)
    
    for k in num_folds:
        col_name = f"fold_{k}_id"
        df[col_name] = -1
        
        # Stratification handles the imbalanced classes (0s and 1s)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=123)
        
        y = df[target_col].values
        # Using dummy X for split logic
        for fold_idx, (_, test_index) in enumerate(skf.split(np.zeros(len(y)), y)):
            df.loc[test_index, col_name] = fold_idx
            
    # Save output (e.g., MOCK_labels.csv -> MOCK_labels_with_folds.csv)
    output_path = input_csv_path.with_name(input_csv_path.stem + "_with_folds" + input_csv_path.suffix)
    df.to_csv(output_path, index=False)
    print(f"Successfully added fold_id columns and saved to: {output_path.name}")
    return output_path

def create_MOCK_files():
    """
    Creates a CSV with fake mutation labels (0s and 1s) but NO fold columns
    Returns a list of paths to the created files
    """
    genes = ["PIK3CA", "NTRK3", "TP53"]
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent
    base_data_path = root / "data" / "processed" / "embeddings_task3"
    created_paths = []

    for gene in genes:
        gene_dir = base_data_path / gene
        input_file = gene_dir / "all_slide_embeddings.csv"
        
        if not input_file.exists():
            print(f"Skipping {gene}: no embeddings found")
            continue

        df = pd.read_csv(input_file)
        
        # Create mock labels only
        np.random.seed(123) 
        # df[gene] = np.random.randint(0, 2, size=len(df))
        mutation_chance = 0.30
        df[gene] = np.random.choice(
            [0, 1], 
            size=len(df), 
            p=[1 - mutation_chance, mutation_chance]
        )

        output_file = gene_dir / f"MOCK_{gene}_embeddings.csv"
        df.to_csv(output_file, index=False)
        print(f"MOCK labels created for {gene}: {output_file.name}")
        created_paths.append((output_file, gene))
    
    return created_paths

if __name__ == "__main__":
    mock_info = create_MOCK_files()
    for file_path, gene_name in mock_info:
        create_stratified_folds(file_path, target_col=gene_name)

    # 3. SELF-TEST: Verification of the final product
    print("\n--- Verification ---")
    for file_path, gene_name in mock_info:
        final_path = file_path.with_name(file_path.stem + "_with_folds" + file_path.suffix)
        if final_path.exists():
            df_final = pd.read_csv(final_path)
            # Check if folds are balanced (5-fold)
            counts = df_final.groupby(['fold_5_id', gene_name]).size().unstack(fill_value=0)
            print(f"Distribution for {gene_name}:\n{counts}\n")