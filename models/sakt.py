import os
import numpy as np
import torch

from torch.nn import Module, Parameter, Embedding, Sequential, Linear, ReLU, \
    MultiheadAttention, LayerNorm, Dropout
from torch.nn.init import kaiming_normal_
from torch.nn.functional import binary_cross_entropy
from sklearn import metrics


class SAKT(Module):
    '''
        Fixed SAKT implementation with dynamic positional encoding

        Args:
            num_q: the total number of the questions(KCs) in the given dataset
            n: the maximum length of the sequence (for positional encoding initialization)
            d: the dimension of the hidden vectors in this model
            num_attn_heads: the number of the attention heads
            dropout: the dropout rate of this model
    '''
    def __init__(self, num_q, n, d, num_attn_heads, dropout):
        super().__init__()
        self.num_q = num_q
        self.n = n
        self.d = d
        self.num_attn_heads = num_attn_heads
        self.dropout = dropout

        self.M = Embedding(self.num_q * 2, self.d)
        self.E = Embedding(self.num_q, d)

        # Initialize positional encoding with maximum expected length
        # We'll dynamically slice it based on actual sequence length
        max_len = max(n, 1000)  # Ensure we can handle longer sequences
        self.P = Parameter(torch.Tensor(max_len, self.d))
        kaiming_normal_(self.P)

        self.attn = MultiheadAttention(
            self.d, self.num_attn_heads, dropout=self.dropout
        )
        self.attn_dropout = Dropout(self.dropout)
        self.attn_layer_norm = LayerNorm(self.d)

        self.FFN = Sequential(
            Linear(self.d, self.d),
            ReLU(),
            Dropout(self.dropout),
            Linear(self.d, self.d),
            Dropout(self.dropout),
        )
        self.FFN_layer_norm = LayerNorm(self.d)

        self.pred = Linear(self.d, 1)

    def forward(self, q, r, qry, temporal_features=None, attempt_features=None):
        '''
            Args:
                q: the question(KC) sequence with the size of [batch_size, n]
                r: the response sequence with the size of [batch_size, n]
                qry: the query sequence with the size of [batch_size, m]
                temporal_features: unused in basic SAKT (for compatibility)
                attempt_features: unused in basic SAKT (for compatibility)

            Returns:
                p: the knowledge level about the query
                attn_weights: the attention weights from the multi-head attention module
        '''
        batch_size = q.size(0)
        seq_len = q.size(1)
        query_len = qry.size(1)

        # Create interaction embeddings
        x = q + self.num_q * r
        M = self.M(x).permute(1, 0, 2)  # [seq_len, batch_size, d]
        E = self.E(qry).permute(1, 0, 2)  # [query_len, batch_size, d]

        # Dynamic positional encoding - slice P to match actual sequence length
        P = self.P[:seq_len].unsqueeze(1)  # [seq_len, 1, d]

        # Add positional encoding
        M = M + P

        # Create causal mask
        causal_mask = torch.triu(
            torch.ones([E.shape[0], M.shape[0]], device=q.device), diagonal=1
        ).bool()

        # Multi-head attention
        S, attn_weights = self.attn(E, M, M, attn_mask=causal_mask)
        S = self.attn_dropout(S)
        S = S.permute(1, 0, 2)  # [batch_size, query_len, d]
        M = M.permute(1, 0, 2)  # [batch_size, seq_len, d]
        E = E.permute(1, 0, 2)  # [batch_size, query_len, d]

        # Residual connection and layer norm
        # Note: We need to match dimensions for residual connection
        if S.shape[1] == M.shape[1]:  # Same sequence length
            residual = M + E
        else:
            # If query length != sequence length, only use E for residual
            residual = E

        S = self.attn_layer_norm(S + residual)

        # Feed-forward network
        F = self.FFN(S)
        F = self.FFN_layer_norm(F + S)

        # Prediction
        p = torch.sigmoid(self.pred(F)).squeeze()

        return p, attn_weights

    def train_model(self, train_loader, test_loader, num_epochs, opt, ckpt_path):
        '''
            Training function with improved error handling
        '''
        aucs = []
        loss_means = []
        max_auc = 0

        for i in range(1, num_epochs + 1):
            loss_mean = []

            for batch_idx, data in enumerate(train_loader):
                try:
                    # Handle different data formats
                    if len(data) == 5:  # Basic format
                        q, r, qshft, rshft, m = data
                    else:  # Extended format (ignore extra features for basic SAKT)
                        q, r, qshft, rshft, m = data[:5]

                    self.train()

                    # Forward pass
                    p, _ = self(q.long(), r.long(), qshft.long())

                    # Apply mask and calculate loss
                    p = torch.masked_select(p, m)
                    t = torch.masked_select(rshft, m)

                    if len(p) == 0:  # Skip if no valid predictions
                        continue

                    opt.zero_grad()
                    loss = binary_cross_entropy(p, t)
                    loss.backward()

                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

                    opt.step()

                    loss_mean.append(loss.detach().cpu().numpy())

                except Exception as e:
                    print(f"Error in training batch {batch_idx}: {e}")
                    print(f"Batch shapes - q: {q.shape}, r: {r.shape}, qshft: {qshft.shape}")
                    continue

            # Evaluation
            with torch.no_grad():
                try:
                    for data in test_loader:
                        # Handle different data formats
                        if len(data) == 5:  # Basic format
                            q, r, qshft, rshft, m = data
                        else:  # Extended format
                            q, r, qshft, rshft, m = data[:5]

                        self.eval()

                        # Forward pass
                        p, _ = self(q.long(), r.long(), qshft.long())

                        # Apply mask
                        p = torch.masked_select(p, m).detach().cpu()
                        t = torch.masked_select(rshft, m).detach().cpu()

                        if len(p) == 0:  # Skip if no valid predictions
                            continue

                        # Calculate AUC
                        auc = metrics.roc_auc_score(
                            y_true=t.numpy(), y_score=p.numpy()
                        )

                        loss_mean_val = np.mean(loss_mean) if loss_mean else float('inf')

                        print(f"Epoch: {i},   AUC: {auc:.4f},   Loss Mean: {loss_mean_val:.4f}")

                        # Save best model
                        if auc > max_auc:
                            torch.save(
                                self.state_dict(),
                                os.path.join(ckpt_path, "model.ckpt")
                            )
                            max_auc = auc

                        aucs.append(auc)
                        loss_means.append(loss_mean_val)

                except Exception as e:
                    print(f"Error in evaluation: {e}")
                    continue

        return aucs, loss_means


class EnhancedSAKT(Module):
    '''
        Enhanced SAKT model with temporal and attempt-based features
    '''
    def __init__(self, num_q, n, d, num_attn_heads, dropout,
                 temporal_dim=3, attempt_dim=2, use_features=True):
        super().__init__()
        self.num_q = num_q
        self.n = n
        self.d = d
        self.num_attn_heads = num_attn_heads
        self.dropout = dropout
        self.temporal_dim = temporal_dim
        self.attempt_dim = attempt_dim
        self.use_features = use_features

        # Basic embeddings
        self.M = Embedding(self.num_q * 2, self.d)
        self.E = Embedding(self.num_q, d)

        # Dynamic positional encoding
        max_len = max(n, 1000)
        self.P = Parameter(torch.Tensor(max_len, self.d))
        kaiming_normal_(self.P)

        # Feature processing layers
        if self.use_features:
            # Temporal feature processing
            self.temporal_proj = Sequential(
                Linear(self.temporal_dim, d // 4),
                ReLU(),
                Dropout(dropout),
                Linear(d // 4, d // 2)
            )

            # Attempt feature processing
            self.attempt_proj = Sequential(
                Linear(self.attempt_dim, d // 4),
                ReLU(),
                Dropout(dropout),
                Linear(d // 4, d // 2)
            )

            # Feature fusion layer
            self.feature_fusion = Sequential(
                Linear(d + d // 2 + d // 2, d),
                ReLU(),
                Dropout(dropout)
            )

        # Multi-head attention
        self.attn = MultiheadAttention(
            self.d, self.num_attn_heads, dropout=self.dropout
        )
        self.attn_dropout = Dropout(self.dropout)
        self.attn_layer_norm = LayerNorm(self.d)

        # Feed-forward network
        self.FFN = Sequential(
            Linear(self.d, self.d),
            ReLU(),
            Dropout(self.dropout),
            Linear(self.d, self.d),
            Dropout(self.dropout),
        )
        self.FFN_layer_norm = LayerNorm(self.d)

        # Prediction layer
        self.pred = Linear(self.d, 1)

    def forward(self, q, r, qry, temporal_features=None, attempt_features=None):
        '''Enhanced forward with feature support'''
        batch_size = q.size(0)
        seq_len = q.size(1)
        query_len = qry.size(1)

        # Basic embeddings
        x = q + self.num_q * r
        M = self.M(x).permute(1, 0, 2)  # [seq_len, batch_size, d]
        E = self.E(qry).permute(1, 0, 2)  # [query_len, batch_size, d]

        # Dynamic positional encoding
        P = self.P[:seq_len].unsqueeze(1)  # [seq_len, 1, d]
        M = M + P

        # Process additional features if available
        if self.use_features and temporal_features is not None and attempt_features is not None:
            # Process temporal features
            temporal_features = temporal_features.permute(1, 0, 2)  # [seq_len, batch_size, temporal_dim]
            temporal_emb = self.temporal_proj(temporal_features)  # [seq_len, batch_size, d//2]

            # Process attempt features
            attempt_features = attempt_features.permute(1, 0, 2)  # [seq_len, batch_size, attempt_dim]
            attempt_emb = self.attempt_proj(attempt_features)  # [seq_len, batch_size, d//2]

            # Concatenate all features
            M_with_features = torch.cat([M, temporal_emb, attempt_emb], dim=-1)  # [seq_len, batch_size, d*2]
            M = self.feature_fusion(M_with_features)  # [seq_len, batch_size, d]

        # Create causal mask
        causal_mask = torch.triu(
            torch.ones([E.shape[0], M.shape[0]], device=q.device), diagonal=1
        ).bool()

        # Multi-head attention
        S, attn_weights = self.attn(E, M, M, attn_mask=causal_mask)
        S = self.attn_dropout(S)

        # Reshape for layer norm
        S = S.permute(1, 0, 2)  # [batch_size, query_len, d]
        M = M.permute(1, 0, 2)  # [batch_size, seq_len, d]
        E = E.permute(1, 0, 2)  # [batch_size, query_len, d]

        # Residual connection handling different sequence lengths
        if S.shape[1] == M.shape[1]:
            residual = M + E
        else:
            residual = E

        S = self.attn_layer_norm(S + residual)

        # Feed-forward network
        F = self.FFN(S)
        F = self.FFN_layer_norm(F + S)

        # Prediction
        p = torch.sigmoid(self.pred(F)).squeeze()

        return p, attn_weights

    def train_model(self, train_loader, test_loader, num_epochs, opt, ckpt_path):
        '''Enhanced training with feature support'''
        aucs = []
        loss_means = []
        max_auc = 0

        for i in range(1, num_epochs + 1):
            loss_mean = []

            for data in train_loader:
                if len(data) == 5:  # Basic data without features
                    q, r, qshft, rshft, m = data
                    temporal_features = None
                    attempt_features = None
                    temporal_features_shft = None
                    attempt_features_shft = None
                else:  # Data with features
                    q, r, qshft, rshft, m, temporal_features, attempt_features, \
                    temporal_features_shft, attempt_features_shft = data

                self.train()

                # Forward pass
                p, _ = self(
                    q.long(), r.long(), qshft.long(),
                    temporal_features_shft, attempt_features_shft
                )

                # Apply mask and calculate loss
                p = torch.masked_select(p, m)
                t = torch.masked_select(rshft, m)

                if len(p) == 0:
                    continue

                opt.zero_grad()
                loss = binary_cross_entropy(p, t)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

                opt.step()

                loss_mean.append(loss.detach().cpu().numpy())

            # Evaluation
            with torch.no_grad():
                for data in test_loader:
                    if len(data) == 5:
                        q, r, qshft, rshft, m = data
                        temporal_features = None
                        attempt_features = None
                        temporal_features_shft = None
                        attempt_features_shft = None
                    else:
                        q, r, qshft, rshft, m, temporal_features, attempt_features, \
                        temporal_features_shft, attempt_features_shft = data

                    self.eval()

                    p, _ = self(
                        q.long(), r.long(), qshft.long(),
                        temporal_features_shft, attempt_features_shft
                    )

                    p = torch.masked_select(p, m).detach().cpu()
                    t = torch.masked_select(rshft, m).detach().cpu()

                    if len(p) == 0:
                        continue

                    auc = metrics.roc_auc_score(
                        y_true=t.numpy(), y_score=p.numpy()
                    )

                    loss_mean_val = np.mean(loss_mean)

                    print(f"Epoch: {i},   AUC: {auc:.4f},   Loss Mean: {loss_mean_val:.4f}")

                    if auc > max_auc:
                        torch.save(
                            self.state_dict(),
                            os.path.join(ckpt_path, "model.ckpt")
                        )
                        max_auc = auc

                    aucs.append(auc)
                    loss_means.append(loss_mean_val)

        return aucs, loss_means
