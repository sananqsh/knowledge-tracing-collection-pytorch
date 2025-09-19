import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

if torch.cuda.is_available():
    from torch.cuda import FloatTensor
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
else:
    from torch import FloatTensor


def match_seq_len(q_seqs, r_seqs, seq_len, pad_val=-1):
    '''
        Original function for basic features only

        Args:
            q_seqs: the question(KC) sequences
            r_seqs: the response sequences
            seq_len: the sequence length to match
            pad_val: the padding value

        Returns:
            proc_q_seqs: processed q_seqs
            proc_r_seqs: processed r_seqs
    '''
    proc_q_seqs = []
    proc_r_seqs = []

    for q_seq, r_seq in zip(q_seqs, r_seqs):
        i = 0
        while i + seq_len + 1 < len(q_seq):
            proc_q_seqs.append(q_seq[i:i + seq_len + 1])
            proc_r_seqs.append(r_seq[i:i + seq_len + 1])
            i += seq_len + 1

        proc_q_seqs.append(
            np.concatenate([
                q_seq[i:],
                np.array([pad_val] * (i + seq_len + 1 - len(q_seq)))
            ])
        )
        proc_r_seqs.append(
            np.concatenate([
                r_seq[i:],
                np.array([pad_val] * (i + seq_len + 1 - len(q_seq)))
            ])
        )

    return proc_q_seqs, proc_r_seqs


def collate_fn(batch, pad_val=-1):
    '''
        Enhanced collate function that handles both basic and feature data

        Returns:
            If basic data (2 elements per sample):
                q_seqs, r_seqs, qshft_seqs, rshft_seqs, mask_seqs

            If feature data (4 elements per sample):
                q_seqs, r_seqs, qshft_seqs, rshft_seqs, mask_seqs,
                temporal_seqs, attempt_seqs, temporal_shft_seqs, attempt_shft_seqs
    '''
    # Check if we have features or just basic data
    sample_length = len(batch[0])

    if sample_length == 2:
        # Basic data only
        return _collate_basic(batch, pad_val)
    elif sample_length == 4:
        # Data with features
        return _collate_with_features(batch, pad_val)
    else:
        raise ValueError(f"Unexpected batch format with {sample_length} elements per sample")


def _collate_basic(batch, pad_val=-1):
    '''Collate function for basic data (backward compatibility)'''
    q_seqs = []
    r_seqs = []
    qshft_seqs = []
    rshft_seqs = []

    for q_seq, r_seq in batch:
        q_seqs.append(FloatTensor(q_seq[:-1]))
        r_seqs.append(FloatTensor(r_seq[:-1]))
        qshft_seqs.append(FloatTensor(q_seq[1:]))
        rshft_seqs.append(FloatTensor(r_seq[1:]))

    q_seqs = pad_sequence(q_seqs, batch_first=True, padding_value=pad_val)
    r_seqs = pad_sequence(r_seqs, batch_first=True, padding_value=pad_val)
    qshft_seqs = pad_sequence(qshft_seqs, batch_first=True, padding_value=pad_val)
    rshft_seqs = pad_sequence(rshft_seqs, batch_first=True, padding_value=pad_val)

    mask_seqs = (q_seqs != pad_val) * (qshft_seqs != pad_val)

    # Apply mask
    q_seqs = q_seqs * mask_seqs
    r_seqs = r_seqs * mask_seqs
    qshft_seqs = qshft_seqs * mask_seqs
    rshft_seqs = rshft_seqs * mask_seqs

    return q_seqs, r_seqs, qshft_seqs, rshft_seqs, mask_seqs


def _collate_with_features(batch, pad_val=-1):
    '''Collate function for data with additional features'''
    q_seqs = []
    r_seqs = []
    qshft_seqs = []
    rshft_seqs = []
    temporal_seqs = []
    attempt_seqs = []
    temporal_shft_seqs = []
    attempt_shft_seqs = []

    for q_seq, r_seq, temporal_seq, attempt_seq in batch:
        # Basic sequences
        q_seqs.append(FloatTensor(q_seq[:-1]))
        r_seqs.append(FloatTensor(r_seq[:-1]))
        qshft_seqs.append(FloatTensor(q_seq[1:]))
        rshft_seqs.append(FloatTensor(r_seq[1:]))

        # Feature sequences
        temporal_seqs.append(FloatTensor(temporal_seq[:-1]))
        attempt_seqs.append(FloatTensor(attempt_seq[:-1]))
        temporal_shft_seqs.append(FloatTensor(temporal_seq[1:]))
        attempt_shft_seqs.append(FloatTensor(attempt_seq[1:]))

    # Pad basic sequences
    q_seqs = pad_sequence(q_seqs, batch_first=True, padding_value=pad_val)
    r_seqs = pad_sequence(r_seqs, batch_first=True, padding_value=pad_val)
    qshft_seqs = pad_sequence(qshft_seqs, batch_first=True, padding_value=pad_val)
    rshft_seqs = pad_sequence(rshft_seqs, batch_first=True, padding_value=pad_val)

    # Pad feature sequences with zeros (not pad_val since these are continuous features)
    temporal_seqs = pad_sequence(temporal_seqs, batch_first=True, padding_value=0.0)
    attempt_seqs = pad_sequence(attempt_seqs, batch_first=True, padding_value=0.0)
    temporal_shft_seqs = pad_sequence(temporal_shft_seqs, batch_first=True, padding_value=0.0)
    attempt_shft_seqs = pad_sequence(attempt_shft_seqs, batch_first=True, padding_value=0.0)

    # Create mask based on question sequences
    mask_seqs = (q_seqs != pad_val) * (qshft_seqs != pad_val)

    # Apply mask to basic sequences
    q_seqs = q_seqs * mask_seqs
    r_seqs = r_seqs * mask_seqs
    qshft_seqs = qshft_seqs * mask_seqs
    rshft_seqs = rshft_seqs * mask_seqs

    # Apply mask to feature sequences (expand mask for feature dimensions)
    mask_expanded_temporal = mask_seqs.unsqueeze(-1).expand_as(temporal_seqs)
    mask_expanded_attempt = mask_seqs.unsqueeze(-1).expand_as(attempt_seqs)

    temporal_seqs = temporal_seqs * mask_expanded_temporal
    attempt_seqs = attempt_seqs * mask_expanded_attempt
    temporal_shft_seqs = temporal_shft_seqs * mask_expanded_temporal
    attempt_shft_seqs = attempt_shft_seqs * mask_expanded_attempt

    return (q_seqs, r_seqs, qshft_seqs, rshft_seqs, mask_seqs,
            temporal_seqs, attempt_seqs, temporal_shft_seqs, attempt_shft_seqs)


def create_feature_mask(features, pad_val=0.0):
    '''
        Create mask for feature sequences

        Args:
            features: feature tensor with shape [batch_size, seq_len, feature_dim]
            pad_val: padding value used for features

        Returns:
            mask: boolean tensor with shape [batch_size, seq_len]
    '''
    # Check if all feature dimensions are padding values
    return (features != pad_val).any(dim=-1)


def normalize_temporal_features(temporal_data):
    '''
        Normalize temporal features to improve training stability

        Args:
            temporal_data: temporal features with shape [batch_size, seq_len, temporal_dim]

        Returns:
            normalized temporal features
    '''
    # Apply log1p to time-based features to handle skewed distributions
    temporal_normalized = temporal_data.clone()

    # Assuming temporal features are [startTime_norm, endTime_norm, timeTaken_norm]
    if temporal_data.size(-1) >= 3:
        # Apply log1p to time taken (index 2) to handle long tail distribution
        temporal_normalized[:, :, 2] = torch.log1p(torch.clamp(temporal_data[:, :, 2], min=0))

    return temporal_normalized


def add_noise_to_features(features, noise_std=0.01, training=True):
    '''
        Add small amount of noise to features during training for regularization

        Args:
            features: feature tensor
            noise_std: standard deviation of Gaussian noise
            training: whether model is in training mode

        Returns:
            features with added noise if training, otherwise unchanged
    '''
    if training and noise_std > 0:
        noise = torch.randn_like(features) * noise_std
        return features + noise
    return features
