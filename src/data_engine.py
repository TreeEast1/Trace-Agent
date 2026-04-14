import os
import pickle
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

SCALER_PATH = os.path.join(os.path.dirname(__file__), '..', 'logs', 'scaler.pkl')


class TimeSeriesDataset(Dataset):
    def __init__(self, features, leak_sizes, lookback=512, horizon=256):
        """
        Args:
            features: np.ndarray of shape (N, num_features) — normalized continuous features
            leak_sizes: np.ndarray of shape (N,) — integer leak size labels
            lookback: input sequence length
            horizon: prediction sequence length
        """
        self.features = features.astype(np.float32)
        self.leak_sizes = leak_sizes.astype(np.int64)
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self):
        return len(self.features) - self.lookback - self.horizon + 1

    def __getitem__(self, idx):
        input_seq = torch.tensor(self.features[idx:idx + self.lookback])
        target_seq = torch.tensor(self.features[idx + self.lookback:idx + self.lookback + self.horizon])
        # leak_size is constant within a window, take from the start of input
        leak_label = torch.tensor(self.leak_sizes[idx])
        return input_seq, target_seq, leak_label


def process_csv_data(data_dir=None):
    """Process CSV files and return combined dataframe with selected features.

    Args:
        data_dir (str, optional): Path to the directory containing the `csv_collectedX` folders.
            If None, defaults to the `Data/simulate` directory relative to this file.
    """
    if data_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        data_dir = os.path.join(base_dir, 'Data', 'simulate')

    if not os.path.isdir(data_dir):
        raise ValueError(f"Data directory not found: {data_dir}")

    all_data = []
    target_col = 'httemp026000717'

    for folder in os.listdir(data_dir):
        if folder.startswith('csv_collected'):
            try:
                leak_size = int(folder.replace('csv_collected', ''))
            except ValueError:
                continue
            folder_path = os.path.join(data_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            for root, _, files in os.walk(folder_path):
                for csv_file in files:
                    if csv_file.endswith('.csv'):
                        csv_path = os.path.join(root, csv_file)
                        df = pd.read_csv(csv_path)
                        df['leak_size'] = leak_size
                        df = df.interpolate(method='linear')
                        all_data.append(df)

    if not all_data:
        raise ValueError(f"No CSV files found in {data_dir}. Ensure the dataset is present.")

    combined_df = pd.concat(all_data, ignore_index=True)

    # Feature selection based on Spearman correlation
    correlations = {}
    for col in combined_df.columns:
        if col != target_col and col != 'leak_size':
            if combined_df[col].nunique() <= 1:
                continue
            corr, _ = spearmanr(combined_df[col], combined_df[target_col])
            if abs(corr) > 0.8:
                correlations[col] = corr

    selected_features = list(correlations.keys()) + [target_col]
    return combined_df[selected_features], combined_df['leak_size'], selected_features


def load_dataset(split='train', batch_size=32):
    """Load and return DataLoader for the dataset with normalization."""
    df, leak_sizes, features = process_csv_data()

    split_idx = int(len(df) * 0.8)

    if split == 'train':
        train_data = df.iloc[:split_idx]
        train_leak = leak_sizes.iloc[:split_idx]

        # Fit scaler on training data only
        scaler = StandardScaler()
        scaled = scaler.fit_transform(train_data.values)

        # Save scaler for inference
        os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
        with open(SCALER_PATH, 'wb') as f:
            pickle.dump({'scaler': scaler, 'features': features}, f)

        dataset = TimeSeriesDataset(scaled, train_leak.values)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)
    else:
        val_data = df.iloc[split_idx:]
        val_leak = leak_sizes.iloc[split_idx:]

        # Load scaler fitted on training data
        with open(SCALER_PATH, 'rb') as f:
            saved = pickle.load(f)
        scaler = saved['scaler']
        scaled = scaler.transform(val_data.values)

        dataset = TimeSeriesDataset(scaled, val_leak.values)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)
