import os

import pickle

import numpy as np
import pandas as pd

from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from models.utils import match_seq_len


DATASET_DIR = "datasets/ASSIST2019/"

class ASSIST2019(Dataset):
    def __init__(self, seq_len, dataset_dir=DATASET_DIR, use_features=True) -> None:
        super().__init__()

        self.dataset_dir = dataset_dir
        self.dataset_path = os.path.join(
            self.dataset_dir, "anonymized_full_release_competition_dataset.csv"
        )
        self.use_features = use_features

        # Check if preprocessed data exists
        cache_files = ["q_seqs.pkl", "r_seqs.pkl", "q_list.pkl", "u_list.pkl", "q2idx.pkl", "u2idx.pkl"]
        if self.use_features:
            cache_files.extend(["temporal_seqs.pkl", "attempt_seqs.pkl", "feature_scalers.pkl"])

        if all(os.path.exists(os.path.join(self.dataset_dir, f)) for f in cache_files):
            self._load_cached_data()
        else:
            self._preprocess_and_cache()

        self.num_u = self.u_list.shape[0]
        self.num_q = self.q_list.shape[0]

        # Set feature dimensions
        if self.use_features:
            self.temporal_dim = 3  # startTime, endTime, timeTaken (normalized)
            self.attempt_dim = 2   # attemptCount, hintCount (normalized)
        else:
            self.temporal_dim = 0
            self.attempt_dim = 0

        if seq_len:
            if self.use_features:
                self.q_seqs, self.r_seqs, self.temporal_seqs, self.attempt_seqs = \
                    self._match_seq_len_with_features(seq_len)
            else:
                self.q_seqs, self.r_seqs = \
                    match_seq_len(self.q_seqs, self.r_seqs, seq_len)

        self.len = len(self.q_seqs)

    def __getitem__(self, index):
        if self.use_features:
            return (self.q_seqs[index], self.r_seqs[index],
                   self.temporal_seqs[index], self.attempt_seqs[index])
        else:
            return self.q_seqs[index], self.r_seqs[index]

    def __len__(self):
        return self.len

    def _load_cached_data(self):
        """Load preprocessed data from cache files"""
        with open(os.path.join(self.dataset_dir, "q_seqs.pkl"), "rb") as f:
            self.q_seqs = pickle.load(f)
        with open(os.path.join(self.dataset_dir, "r_seqs.pkl"), "rb") as f:
            self.r_seqs = pickle.load(f)
        with open(os.path.join(self.dataset_dir, "q_list.pkl"), "rb") as f:
            self.q_list = pickle.load(f)
        with open(os.path.join(self.dataset_dir, "u_list.pkl"), "rb") as f:
            self.u_list = pickle.load(f)
        with open(os.path.join(self.dataset_dir, "q2idx.pkl"), "rb") as f:
            self.q2idx = pickle.load(f)
        with open(os.path.join(self.dataset_dir, "u2idx.pkl"), "rb") as f:
            self.u2idx = pickle.load(f)

        if self.use_features:
            with open(os.path.join(self.dataset_dir, "temporal_seqs.pkl"), "rb") as f:
                self.temporal_seqs = pickle.load(f)
            with open(os.path.join(self.dataset_dir, "attempt_seqs.pkl"), "rb") as f:
                self.attempt_seqs = pickle.load(f)
            with open(os.path.join(self.dataset_dir, "feature_scalers.pkl"), "rb") as f:
                self.feature_scalers = pickle.load(f)

    def _preprocess_and_cache(self):
        """Preprocess data and cache to files"""
        df = pd.read_csv(self.dataset_path, encoding="ISO-8859-1")
        df = df[(df["correct"] == 0) | (df["correct"] == 1)]

        # Basic preprocessing
        u_list = np.unique(df["studentId"].values)
        q_list = np.unique(df["problemId"].values)
        u2idx = {u: idx for idx, u in enumerate(u_list)}
        q2idx = {q: idx for idx, q in enumerate(q_list)}

        # Initialize containers
        q_seqs = []
        r_seqs = []

        if self.use_features:
            temporal_seqs = []
            attempt_seqs = []

            # Prepare feature scalers
            temporal_scaler = StandardScaler()
            attempt_scaler = StandardScaler()

            # Process temporal features (handle missing values)
            df = self._process_temporal_features(df)

            # Fit scalers on all data
            temporal_features = df[['startTime_norm', 'endTime_norm', 'timeTaken_norm']].fillna(0)
            attempt_features = df[['attemptCount', 'hintCount']].fillna(0)

            temporal_scaler.fit(temporal_features)
            attempt_scaler.fit(attempt_features)

        df['logId'] = range(1, len(df) + 1)
        # Process each user's sequence
        for u in u_list:
            df_u = df[df["studentId"] == u].sort_values("logId")

            # Basic sequences
            q_seq = np.array([q2idx[q] for q in df_u["problemId"].values])
            r_seq = df_u["correct"].values

            q_seqs.append(q_seq)
            r_seqs.append(r_seq)

            if self.use_features:
                # Temporal features
                temporal_features = df_u[['startTime_norm', 'endTime_norm', 'timeTaken_norm']].fillna(0)
                temporal_features_scaled = temporal_scaler.transform(temporal_features)
                temporal_seqs.append(temporal_features_scaled.astype(np.float32))

                # Attempt features
                attempt_features = df_u[['attemptCount', 'hintCount']].fillna(0)
                attempt_features_scaled = attempt_scaler.transform(attempt_features)
                attempt_seqs.append(attempt_features_scaled.astype(np.float32))

        # Save basic data
        self._save_basic_data(q_seqs, r_seqs, q_list, u_list, q2idx, u2idx)

        if self.use_features:
            # Save feature data
            self._save_feature_data(temporal_seqs, attempt_seqs, {
                'temporal_scaler': temporal_scaler,
                'attempt_scaler': attempt_scaler
            })

            self.temporal_seqs = temporal_seqs
            self.attempt_seqs = attempt_seqs
            self.feature_scalers = {
                'temporal_scaler': temporal_scaler,
                'attempt_scaler': attempt_scaler
            }

        # Store processed data
        self.q_seqs = q_seqs
        self.r_seqs = r_seqs
        self.q_list = q_list
        self.u_list = u_list
        self.q2idx = q2idx
        self.u2idx = u2idx

    def _process_temporal_features(self, df):
        """Process temporal features with proper handling of timestamps"""
        # Convert timestamps if they exist
        if 'startTime' in df.columns:
            df['startTime'] = pd.to_datetime(df['startTime'], errors='coerce')
            df['endTime'] = pd.to_datetime(df['endTime'], errors='coerce')

            # Normalize timestamps to seconds from first timestamp
            min_time = df['startTime'].min()
            df['startTime_norm'] = (df['startTime'] - min_time).dt.total_seconds()
            df['endTime_norm'] = (df['endTime'] - min_time).dt.total_seconds()

            # Calculate actual time taken if not available
            if 'timeTaken' not in df.columns:
                df['timeTaken'] = (df['endTime'] - df['startTime']).dt.total_seconds()

            df['timeTaken_norm'] = df['timeTaken']
        else:
            # If temporal features don't exist, create dummy ones
            df['startTime_norm'] = 0
            df['endTime_norm'] = 0
            df['timeTaken_norm'] = 0

        # Handle attempt features
        if 'attemptCount' not in df.columns:
            df['attemptCount'] = 1
        if 'hintCount' not in df.columns:
            df['hintCount'] = 0

        return df

    def _save_basic_data(self, q_seqs, r_seqs, q_list, u_list, q2idx, u2idx):
        """Save basic preprocessed data"""
        with open(os.path.join(self.dataset_dir, "q_seqs.pkl"), "wb") as f:
            pickle.dump(q_seqs, f)
        with open(os.path.join(self.dataset_dir, "r_seqs.pkl"), "wb") as f:
            pickle.dump(r_seqs, f)
        with open(os.path.join(self.dataset_dir, "q_list.pkl"), "wb") as f:
            pickle.dump(q_list, f)
        with open(os.path.join(self.dataset_dir, "u_list.pkl"), "wb") as f:
            pickle.dump(u_list, f)
        with open(os.path.join(self.dataset_dir, "q2idx.pkl"), "wb") as f:
            pickle.dump(q2idx, f)
        with open(os.path.join(self.dataset_dir, "u2idx.pkl"), "wb") as f:
            pickle.dump(u2idx, f)

    def _save_feature_data(self, temporal_seqs, attempt_seqs, scalers):
        """Save feature data"""
        with open(os.path.join(self.dataset_dir, "temporal_seqs.pkl"), "wb") as f:
            pickle.dump(temporal_seqs, f)
        with open(os.path.join(self.dataset_dir, "attempt_seqs.pkl"), "wb") as f:
            pickle.dump(attempt_seqs, f)
        with open(os.path.join(self.dataset_dir, "feature_scalers.pkl"), "wb") as f:
            pickle.dump(scalers, f)

    def _match_seq_len_with_features(self, seq_len, pad_val=-1):
        """Match sequence length for all data including features"""
        proc_q_seqs = []
        proc_r_seqs = []
        proc_temporal_seqs = []
        proc_attempt_seqs = []

        for q_seq, r_seq, temp_seq, att_seq in zip(
            self.q_seqs, self.r_seqs, self.temporal_seqs, self.attempt_seqs
        ):
            i = 0
            while i + seq_len + 1 < len(q_seq):
                proc_q_seqs.append(q_seq[i:i + seq_len + 1])
                proc_r_seqs.append(r_seq[i:i + seq_len + 1])
                proc_temporal_seqs.append(temp_seq[i:i + seq_len + 1])
                proc_attempt_seqs.append(att_seq[i:i + seq_len + 1])

                i += seq_len + 1

            # Handle remaining sequence with padding
            remaining_len = len(q_seq) - i
            if remaining_len > 0:
                pad_len = seq_len + 1 - remaining_len

                proc_q_seqs.append(
                    np.concatenate([
                        q_seq[i:],
                        np.array([pad_val] * pad_len)
                    ])
                )
                proc_r_seqs.append(
                    np.concatenate([
                        r_seq[i:],
                        np.array([pad_val] * pad_len)
                    ])
                )
                proc_temporal_seqs.append(
                    np.concatenate([
                        temp_seq[i:],
                        np.zeros((pad_len, self.temporal_dim), dtype=np.float32)
                    ])
                )
                proc_attempt_seqs.append(
                    np.concatenate([
                        att_seq[i:],
                        np.zeros((pad_len, self.attempt_dim), dtype=np.float32)
                    ])
                )

        return proc_q_seqs, proc_r_seqs, proc_temporal_seqs, proc_attempt_seqs
