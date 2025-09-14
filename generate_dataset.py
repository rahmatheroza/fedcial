import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
import argparse

def generate_dataset(input_csv, output_csv, test_size=0.2):
    # Load CSV file
    df = pd.read_csv(input_csv)
    # df = df[df['target'] != 2]
    
    # Get unique clients
    clients = df['client'].unique()
    
    # Initialize an empty list to store the split dataframes
    split_dfs = []
    
    for client in clients:
        # Filter data for the current client
        client_df = df[df['client'] == client]
        
        # Split the data for the current client
        train, test = train_test_split(client_df, test_size=test_size, stratify=client_df['target'])
        
        # Add 'fold' column
        train['fold'] = 'train'
        test['fold'] = 'test'
        
        # Combine train and test data
        client_split = pd.concat([train, test])
        
        # Add 'fold2' column
        client_split['fold2'] = client_split['fold'] + '_' + client_split['client'].astype(str)
        
        # Append to the list of split dataframes
        split_dfs.append(client_split)
    
    # Combine all split dataframes
    final_df = pd.concat(split_dfs)
    
    # Save to new CSV file
    final_df.to_csv(output_csv, index=False)
    print(f"Dataset saved to {output_csv}")

def generate_k_fold_datasets(input_csv, output_prefix, k):
    # Load CSV file
    df = pd.read_csv(input_csv)
    
    # Ensure required columns exist
    required_columns = {"image", "target", "client"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"Input CSV must contain columns: {required_columns}")
    
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    
    # Get unique clients
    clients = df['client'].unique()
    # Initialize an empty list to store the split dataframes
    split_dfs = [[] for _ in range(len(k))]
    for client in clients:
        # Filter data for the current client
        client_df = df[df['client'] == client]

        for fold, (train_idx, test_idx) in enumerate(skf.split(client_df, client_df["target"])):
            train_df = client_df.iloc[train_idx].copy()
            test_df = client_df.iloc[test_idx].copy()
            
            # Assign fold labels
            train_df["fold"] = "train"
            test_df["fold"] = "test"
            
            # Concatenate back
            fold_df = pd.concat([train_df, test_df]).reset_index(drop=True)
            
            # Create fold2 column
            fold_df["fold2"] = fold_df["fold"] + "_" + fold_df["client"].astype(str)

            # Append to the list of split dataframes
            split_dfs[fold].append(fold_df)
            
    # Save each fold dataset
    for fold in range(k):
        output_csv = f"{output_prefix}_fold{fold + 1}.csv"
        fold_df.to_csv(output_csv, index=False)
        print(f"Fold {fold + 1} dataset saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="Path to the input CSV file")
    parser.add_argument("--output_csv", required=True, help="Path to save the output CSV file")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of test data (default: 0.2)")
    parser.add_argument("--k_fold", type=int, default=0, help="If generate dataset into k fold (default: 0)")
    
    args = parser.parse_args()
    if args.k_fold != 0:
        generate_k_fold_datasets(args.input_csv, args.output_csv, args.cross_validation)
    else:
        generate_dataset(args.input_csv, args.output_csv, args.test_size)
