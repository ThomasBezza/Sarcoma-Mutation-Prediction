import pandas as pd
import os

def validate_consolidated_files():
    # Define the two base directories
    old_base = r'C:\Users\jason\Sarcoma-Mutation-Prediction\data\processed\embeddings_task3'
    new_base = r'C:\Users\jason\Sarcoma-Mutation-Prediction\data\processed\embeddings_task3_using_LongNet'
    
    mutations = ["NTRK3", "PIK3CA", "TP53", "TP53_WT"]

    print(f"{'Mutation':<10} | {'Status':<15} | {'Difference Details'}")
    print("-" * 75)

    for mut in mutations:
        old_file = os.path.join(old_base, mut, 'all_slide_embeddings.csv')
        new_file = os.path.join(new_base, mut, 'all_slide_embeddings.csv')

        # Check if both files exist before comparing
        if not os.path.exists(old_file):
            print(f"{mut:<10} | [!] MISSING OLD | File not found in revived folder.")
            continue
        if not os.path.exists(new_file):
            print(f"{mut:<10} | [!] MISSING NEW | File not found in LongNet folder.")
            continue

        try:
            # Load the patient_id columns
            df_old = pd.read_csv(old_file)
            df_new = pd.read_csv(new_file)
            
            old_ids = set(df_old['patient_id'].unique())
            new_ids = set(df_new['patient_id'].unique())

            if old_ids == new_ids:
                print(f"{mut:<10} | [✓] PERFECT     | Both contain the same {len(new_ids)} IDs.")
            else:
                missing_in_new = old_ids - new_ids
                extra_in_new = new_ids - old_ids
                
                parts = []
                if missing_in_new:
                    parts.append(f"{len(missing_in_new)} removed")
                if extra_in_new:
                    parts.append(f"{len(extra_in_new)} added")
                
                print(f"{mut:<10} | [!] MISMATCH    | {', '.join(parts)}")
                
                # Print the specific IDs for clarity
                if missing_in_new:
                    print(f"   -> Removed: {sorted(list(missing_in_new))}")
                if extra_in_new:
                    print(f"   -> Added:   {sorted(list(extra_in_new))}")

        except Exception as e:
            print(f"{mut:<10} | [X] ERROR       | {str(e)}")

if __name__ == "__main__":
    validate_consolidated_files()