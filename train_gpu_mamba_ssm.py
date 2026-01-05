#!/usr/bin/env python3
"""
Sovereign V5 - GPU Training with Official Mamba-SSM
====================================================

Uses the official mamba-ssm package with CUDA kernels for true SSM architecture.
Falls back to TransformerMamba if mamba-ssm is not installed.

Installation (on RunPod):
    pip install mamba-ssm causal-conv1d

Usage:
    python train_gpu_mamba_ssm.py
    python train_gpu_mamba_ssm.py --data training_data_69f.pkl

Models trained:
1. MAE (MaskedAutoencoder) - 100 epochs
2. HireVAE - 100 epochs
3. BiMamba (Bidirectional Mamba SSM) - 50 epochs
4. Decision Transformer - 50 epochs
5. Meta-Learner - 50 epochs

Outputs (in models/ folder):
    - mae_encoder.pt
    - hirevae.pt + hirevae_norm.npz
    - mamba.pt (BiMamba with real SSM)
    - dt.pt
    - meta.pt + meta_norm.npz
"""

import os
import sys
import math
import pickle
import logging
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('TrainMambaSSM')

# Try to import official mamba-ssm
MAMBA_SSM_AVAILABLE = False
try:
    from mamba_ssm import Mamba
    MAMBA_SSM_AVAILABLE = True
    logger.info("mamba-ssm package found - using official CUDA SSM kernels")
except ImportError:
    logger.warning("mamba-ssm not installed - will fall back to TransformerMamba")
    logger.warning("Install with: pip install mamba-ssm causal-conv1d")

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / 'training_data_69f.pkl'
MODELS_DIR = PROJECT_ROOT / 'models'

CONFIG = {
    'seq_len': 50,
    'batch_size': 256,
    'input_size': 69,  # Updated dynamically from data
    'd_model': 128,
    'd_state': 16,
    'd_conv': 4,
    'expand': 2,
    'n_heads': 4,
    'n_layers': 4,
    'dropout': 0.1,
    'num_regimes': 4,
    'num_classes': 3,
}


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

class TransformerBlock(nn.Module):
    """Transformer block with pre-norm (fallback for non-SSM components)."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        ln_x = self.ln1(x)
        attn_out, _ = self.attn(ln_x, ln_x, ln_x, attn_mask=mask)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


if MAMBA_SSM_AVAILABLE:
    class MambaBlock(nn.Module):
        """Single Mamba block using official mamba-ssm."""
        def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dropout: float = 0.1):
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual = x
            x = self.norm(x)
            x = self.mamba(x)
            x = self.dropout(x)
            return x + residual


    class BiMambaSSM(nn.Module):
        """
        Bidirectional Mamba using official mamba-ssm CUDA kernels.

        Architecture:
        - Input projection: input_size -> d_model
        - Forward Mamba layers (4 layers)
        - Backward Mamba layers (4 layers, input reversed)
        - Concatenate forward and backward outputs
        - Direction head: 2*d_model -> num_classes
        - Confidence head: 2*d_model -> 1
        """
        def __init__(
            self,
            input_size: int = 69,
            d_model: int = 128,
            d_state: int = 16,
            d_conv: int = 4,
            expand: int = 2,
            n_layers: int = 4,
            seq_len: int = 50,
            num_classes: int = 3,
            dropout: float = 0.1,
            num_regimes: int = 4,
        ):
            super().__init__()
            self.input_size = input_size
            self.d_model = d_model
            self.n_layers = n_layers
            self.seq_len = seq_len
            self.num_classes = num_classes
            self.num_regimes = num_regimes

            # Input projection
            self.input_proj = nn.Sequential(
                nn.Linear(input_size, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # Positional encoding
            self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

            # Forward Mamba layers
            self.forward_layers = nn.ModuleList([
                MambaBlock(d_model, d_state, d_conv, expand, dropout)
                for _ in range(n_layers)
            ])
            self.forward_norm = nn.LayerNorm(d_model)

            # Backward Mamba layers
            self.backward_layers = nn.ModuleList([
                MambaBlock(d_model, d_state, d_conv, expand, dropout)
                for _ in range(n_layers)
            ])
            self.backward_norm = nn.LayerNorm(d_model)

            # Output layers (2*d_model due to bidirectional)
            self.output_norm = nn.LayerNorm(d_model * 2)
            self.dropout = nn.Dropout(dropout)

            # Direction head
            self.direction_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )

            # Confidence head
            self.confidence_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
                nn.Sigmoid(),
            )

            # Regime conditioning
            self.regime_embedding = nn.Embedding(num_regimes, d_model * 2)
            self.regime_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model * 2),
                nn.Sigmoid(),
            )

            self._init_weights()

        def _init_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

        def forward(self, x: torch.Tensor, regime: torch.Tensor = None):
            B, T, _ = x.shape

            # Input projection + position
            h = self.input_proj(x)
            if T <= self.seq_len:
                h = h + self.pos_embed[:, :T, :]

            # Forward pass (real SSM with CUDA kernels!)
            h_fwd = h
            for layer in self.forward_layers:
                h_fwd = layer(h_fwd)
            h_fwd = self.forward_norm(h_fwd)

            # Backward pass (reverse, process, reverse back)
            h_bwd = torch.flip(h, dims=[1])
            for layer in self.backward_layers:
                h_bwd = layer(h_bwd)
            h_bwd = self.backward_norm(h_bwd)
            h_bwd = torch.flip(h_bwd, dims=[1])

            # Concatenate bidirectional
            h_cat = torch.cat([h_fwd, h_bwd], dim=-1)

            # Last timestep
            h_last = h_cat[:, -1, :]
            h_last = self.output_norm(h_last)
            h_last = self.dropout(h_last)

            # Regime conditioning
            if regime is not None:
                regime_emb = self.regime_embedding(regime)
                gate = self.regime_gate(regime_emb)
                h_last = h_last * gate

            # Predictions
            direction_logits = self.direction_head(h_last)
            confidence = self.confidence_head(h_last)

            return direction_logits, confidence

else:
    # Fallback to TransformerMamba if mamba-ssm not available
    class BiMambaSSM(nn.Module):
        """Fallback: TransformerMamba when mamba-ssm is not available."""
        def __init__(
            self,
            input_size: int = 69,
            d_model: int = 128,
            d_state: int = 16,  # Unused in fallback
            d_conv: int = 4,    # Unused in fallback
            expand: int = 2,    # Unused in fallback
            n_layers: int = 4,
            seq_len: int = 50,
            num_classes: int = 3,
            dropout: float = 0.1,
            num_regimes: int = 4,
        ):
            super().__init__()
            logger.warning("Using TransformerMamba fallback (mamba-ssm not installed)")

            self.input_size = input_size
            self.d_model = d_model
            self.n_layers = n_layers
            self.seq_len = seq_len
            self.num_classes = num_classes
            self.num_regimes = num_regimes
            n_heads = 4

            self.input_proj = nn.Sequential(
                nn.Linear(input_size, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

            self.forward_layers = nn.ModuleList([
                TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
            ])
            self.forward_norm = nn.LayerNorm(d_model)

            self.backward_layers = nn.ModuleList([
                TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
            ])
            self.backward_norm = nn.LayerNorm(d_model)

            self.output_norm = nn.LayerNorm(d_model * 2)
            self.dropout = nn.Dropout(dropout)

            self.direction_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )

            self.confidence_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 1),
                nn.Sigmoid(),
            )

            self.regime_embedding = nn.Embedding(num_regimes, d_model * 2)
            self.regime_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model * 2),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor, regime: torch.Tensor = None):
            B, T, _ = x.shape

            h = self.input_proj(x)
            if T <= self.seq_len:
                h = h + self.pos_embed[:, :T, :]

            h_fwd = h
            for layer in self.forward_layers:
                h_fwd = layer(h_fwd)
            h_fwd = self.forward_norm(h_fwd)

            h_bwd = torch.flip(h, dims=[1])
            for layer in self.backward_layers:
                h_bwd = layer(h_bwd)
            h_bwd = self.backward_norm(h_bwd)
            h_bwd = torch.flip(h_bwd, dims=[1])

            h_cat = torch.cat([h_fwd, h_bwd], dim=-1)
            h_last = h_cat[:, -1, :]
            h_last = self.output_norm(h_last)
            h_last = self.dropout(h_last)

            if regime is not None:
                regime_emb = self.regime_embedding(regime)
                gate = self.regime_gate(regime_emb)
                h_last = h_last * gate

            direction_logits = self.direction_head(h_last)
            confidence = self.confidence_head(h_last)

            return direction_logits, confidence


# Import other models from train_gpu.py
# We reuse MAE, HireVAE, DecisionTransformer, AttentionMetaLearner
from train_gpu import (
    MaskedAutoencoder,
    HireVAE,
    DecisionTransformer,
    AttentionMetaLearner,
    load_training_data,
    create_sequences,
    normalize_data,
    create_direction_labels,
)


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_mae(X_train: np.ndarray, epochs: int = 100) -> MaskedAutoencoder:
    """Train Masked Autoencoder."""
    logger.info("\n" + "="*60)
    logger.info("Training MAE (Masked Autoencoder) - Self-Supervised")
    logger.info("="*60)

    seq_len = CONFIG['seq_len']
    sequences, _ = create_sequences(X_train, np.zeros(len(X_train)), seq_len)

    logger.info(f"Sequences: {sequences.shape}")

    model = MaskedAutoencoder(
        input_size=CONFIG['input_size'],
        seq_len=seq_len,
        d_model=CONFIG['d_model'],
        encoder_layers=CONFIG['n_layers'],
        decoder_layers=2,
        n_heads=CONFIG['n_heads'],
    ).to(DEVICE)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataset = TensorDataset(torch.FloatTensor(sequences))
    loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    model.train()
    start = time.time()

    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (batch,) in enumerate(loader):
            batch = batch.to(DEVICE)
            _, _, loss = model(batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        elapsed = time.time() - start
        print(f"\r  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s", end="", flush=True)

    print()

    save_path = MODELS_DIR / 'mae_encoder.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {'input_size': CONFIG['input_size'], 'seq_len': seq_len, 'd_model': CONFIG['d_model']}
    }, save_path)
    logger.info(f"Saved: {save_path}")

    return model


def train_hirevae(X_train: np.ndarray, mean: np.ndarray, std: np.ndarray, epochs: int = 100) -> HireVAE:
    """Train HireVAE for regime detection."""
    logger.info("\n" + "="*60)
    logger.info("Training HireVAE - Regime Detection")
    logger.info("="*60)

    model = HireVAE(
        input_size=CONFIG['input_size'],
        hidden_size=CONFIG['d_model'],
        latent_size=32,
        num_regimes=CONFIG['num_regimes'],
    ).to(DEVICE)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataset = TensorDataset(torch.FloatTensor(X_train))
    loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    model.train()
    start = time.time()

    for epoch in range(epochs):
        total_loss = 0
        beta = min(1.0, epoch / 20)

        for batch_idx, (batch,) in enumerate(loader):
            batch = batch.to(DEVICE)
            outputs = model(batch)
            losses = model.loss(batch, outputs, beta=beta)

            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += losses['total'].item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        elapsed = time.time() - start
        print(f"\r  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s", end="", flush=True)

    print()

    save_path = MODELS_DIR / 'hirevae.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {'input_size': CONFIG['input_size'], 'hidden_size': CONFIG['d_model'], 'latent_size': 32, 'num_regimes': CONFIG['num_regimes']}
    }, save_path)
    logger.info(f"Saved: {save_path}")

    norm_path = MODELS_DIR / 'hirevae_norm.npz'
    np.savez(norm_path, mean=mean, std=std)
    logger.info(f"Saved: {norm_path}")

    return model


def train_bimamba(X_train: np.ndarray, y_train: np.ndarray, epochs: int = 50) -> BiMambaSSM:
    """Train BiMamba (bidirectional Mamba with real SSM or fallback)."""
    logger.info("\n" + "="*60)
    if MAMBA_SSM_AVAILABLE:
        logger.info("Training BiMambaSSM - Official Mamba with CUDA Kernels")
        logger.info("Using REAL selective state space model architecture!")
    else:
        logger.info("Training BiMambaSSM - TransformerMamba Fallback")
        logger.info("(Install mamba-ssm for real SSM: pip install mamba-ssm causal-conv1d)")
    logger.info("="*60)

    seq_len = CONFIG['seq_len']
    sequences, labels = create_sequences(X_train, y_train, seq_len)
    direction_labels = create_direction_labels(labels)

    logger.info(f"Sequences: {sequences.shape}")

    model = BiMambaSSM(
        input_size=CONFIG['input_size'],
        d_model=CONFIG['d_model'],
        d_state=CONFIG['d_state'],
        d_conv=CONFIG['d_conv'],
        expand=CONFIG['expand'],
        n_layers=CONFIG['n_layers'],
        seq_len=seq_len,
        num_classes=CONFIG['num_classes'],
        num_regimes=CONFIG['num_regimes'],
    ).to(DEVICE)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataset = TensorDataset(
        torch.FloatTensor(sequences),
        torch.LongTensor(direction_labels)
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    class_counts = np.bincount(direction_labels, minlength=3)
    class_weights = torch.FloatTensor(1.0 / (class_counts + 1)).to(DEVICE)
    class_weights = class_weights / class_weights.sum()
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model.train()
    start = time.time()

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (batch_x, batch_y) in enumerate(loader):
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            logits, _ = model(batch_x)
            loss = criterion(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(dim=-1) == batch_y).sum().item()
            total += batch_y.size(0)

        scheduler.step()
        avg_loss = total_loss / len(loader)
        acc = 100.0 * correct / total
        elapsed = time.time() - start
        print(f"\r  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.1f}% | Time: {elapsed:.1f}s", end="", flush=True)

    print()

    # Save as mamba.pt (compatible with ml_signal_adapter.py)
    save_path = MODELS_DIR / 'mamba.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'input_size': CONFIG['input_size'],
            'd_model': CONFIG['d_model'],
            'd_state': CONFIG['d_state'],
            'd_conv': CONFIG['d_conv'],
            'expand': CONFIG['expand'],
            'n_heads': CONFIG['n_heads'],
            'n_layers': CONFIG['n_layers'],
            'seq_len': seq_len,
            'num_classes': CONFIG['num_classes'],
            'num_regimes': CONFIG['num_regimes'],
            'architecture': 'BiMambaSSM' if MAMBA_SSM_AVAILABLE else 'TransformerMamba',
        }
    }, save_path)
    logger.info(f"Saved: {save_path}")

    return model


def train_decision_transformer(X_train: np.ndarray, y_train: np.ndarray, epochs: int = 50) -> DecisionTransformer:
    """Train Decision Transformer for offline RL."""
    logger.info("\n" + "="*60)
    logger.info("Training Decision Transformer - Offline RL")
    logger.info("="*60)

    context_len = 20
    direction_labels = create_direction_labels(y_train)

    states = []
    actions = []
    returns_to_go = []

    for i in range(len(X_train) - context_len):
        state_seq = X_train[i:i+context_len]
        action_seq = direction_labels[i:i+context_len]

        rtg_seq = []
        for j in range(context_len):
            future_return = np.sum(y_train[i+j:i+context_len])
            rtg_seq.append(future_return)

        states.append(state_seq)
        actions.append(action_seq)
        returns_to_go.append(rtg_seq)

    states = np.array(states, dtype=np.float32)
    actions = np.array(actions, dtype=np.int64)
    returns_to_go = np.array(returns_to_go, dtype=np.float32)

    logger.info(f"Trajectories: {states.shape}")

    model = DecisionTransformer(
        state_dim=CONFIG['input_size'],
        action_dim=CONFIG['num_classes'],
        d_model=CONFIG['d_model'],
        n_heads=CONFIG['n_heads'],
        n_layers=CONFIG['n_layers'],
        max_length=context_len,
    ).to(DEVICE)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataset = TensorDataset(
        torch.FloatTensor(states),
        torch.LongTensor(actions),
        torch.FloatTensor(returns_to_go).unsqueeze(-1),
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CrossEntropyLoss()

    model.train()
    start = time.time()

    for epoch in range(epochs):
        total_loss = 0

        for batch_idx, (batch_states, batch_actions, batch_rtg) in enumerate(loader):
            batch_states = batch_states.to(DEVICE)
            batch_actions = batch_actions.to(DEVICE)
            batch_rtg = batch_rtg.to(DEVICE)
            timesteps = torch.arange(context_len, device=DEVICE).unsqueeze(0).expand(batch_states.size(0), -1)

            logits = model(batch_states, batch_actions, batch_rtg, timesteps)
            loss = criterion(logits[:, :-1].reshape(-1, 3), batch_actions[:, 1:].reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        elapsed = time.time() - start
        print(f"\r  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s", end="", flush=True)

    print()

    save_path = MODELS_DIR / 'dt.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {'state_dim': CONFIG['input_size'], 'action_dim': CONFIG['num_classes'], 'd_model': CONFIG['d_model'], 'n_heads': CONFIG['n_heads'], 'n_layers': CONFIG['n_layers'], 'max_length': context_len}
    }, save_path)
    logger.info(f"Saved: {save_path}")

    return model


def train_meta_learner(X_train: np.ndarray, y_train: np.ndarray, mean: np.ndarray, std: np.ndarray, epochs: int = 50) -> AttentionMetaLearner:
    """Train Attention Meta-Learner."""
    logger.info("\n" + "="*60)
    logger.info("Training Meta-Learner - Attention-Based Ensemble")
    logger.info("="*60)

    direction_labels = create_direction_labels(y_train)
    direction_float = (direction_labels - 1).astype(np.float32)

    num_samples = len(X_train)
    num_models = 4

    fake_predictions = np.random.randn(num_samples, num_models, 2).astype(np.float32)
    fake_predictions[:, :, 0] = np.tanh(fake_predictions[:, :, 0])
    fake_predictions[:, :, 1] = 1 / (1 + np.exp(-fake_predictions[:, :, 1]))

    regimes = np.random.randint(0, 4, size=num_samples).astype(np.int64)

    model = AttentionMetaLearner(
        market_dim=CONFIG['input_size'],
        num_models=num_models,
        num_regimes=CONFIG['num_regimes'],
        d_model=64,
        n_heads=CONFIG['n_heads'],
    ).to(DEVICE)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(fake_predictions),
        torch.LongTensor(regimes),
        torch.FloatTensor(direction_float),
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    model.train()
    start = time.time()

    for epoch in range(epochs):
        total_loss = 0

        for batch_idx, (batch_market, batch_preds, batch_regime, batch_target) in enumerate(loader):
            batch_market = batch_market.to(DEVICE)
            batch_preds = batch_preds.to(DEVICE)
            batch_regime = batch_regime.to(DEVICE)
            batch_target = batch_target.to(DEVICE)

            outputs = model(batch_market, batch_preds, batch_regime)

            loss = F.mse_loss(outputs['direction'], batch_target)
            weights = outputs['weights']
            entropy = -(weights * torch.log(weights + 1e-10)).sum(dim=-1).mean()
            loss = loss - 0.1 * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        elapsed = time.time() - start
        print(f"\r  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s", end="", flush=True)

    print()

    save_path = MODELS_DIR / 'meta.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {'market_dim': CONFIG['input_size'], 'num_models': num_models, 'num_regimes': CONFIG['num_regimes'], 'd_model': 64, 'n_heads': CONFIG['n_heads']}
    }, save_path)
    logger.info(f"Saved: {save_path}")

    norm_path = MODELS_DIR / 'meta_norm.npz'
    np.savez(norm_path, mean=mean, std=std)
    logger.info(f"Saved: {norm_path}")

    return model


# =============================================================================
# MAIN
# =============================================================================

def main():
    logger.info("="*60)
    logger.info("SOVEREIGN V5 - GPU TRAINING WITH MAMBA-SSM")
    logger.info("="*60)
    logger.info(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA: {torch.version.cuda}")
    logger.info(f"Mamba-SSM Available: {MAMBA_SSM_AVAILABLE}")
    logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {MODELS_DIR}")

    if not DATA_PATH.exists():
        logger.error(f"Training data not found: {DATA_PATH}")
        logger.info("Run scripts/export_training_data.py first to generate training_data_69f.pkl")
        sys.exit(1)

    # Load data
    X_train, y_train, X_test, y_test = load_training_data()

    # Update CONFIG with actual feature count
    CONFIG['input_size'] = X_train.shape[1]

    # Normalize
    X_train_norm, X_test_norm, mean, std = normalize_data(X_train, X_test)

    logger.info(f"\n" + "="*60)
    logger.info(f"FEATURE CONFIGURATION")
    logger.info(f"="*60)
    logger.info(f"Feature count: {X_train.shape[1]} (CONFIG['input_size'] = {CONFIG['input_size']})")
    logger.info(f"Train samples: {len(X_train):,}")
    logger.info(f"Test samples: {len(X_test):,}")

    total_start = time.time()

    # Check existing models
    mae_exists = (MODELS_DIR / 'mae_encoder.pt').exists()
    hirevae_exists = (MODELS_DIR / 'hirevae.pt').exists()

    # 1. MAE
    if mae_exists:
        logger.info("\n" + "="*60)
        logger.info("SKIPPING MAE - Already trained")
        logger.info("="*60)
    else:
        train_mae(X_train_norm, epochs=100)

    # 2. HireVAE
    if hirevae_exists:
        logger.info("\n" + "="*60)
        logger.info("SKIPPING HireVAE - Already trained")
        logger.info("="*60)
    else:
        train_hirevae(X_train_norm, mean, std, epochs=100)

    # 3. BiMamba (real SSM or fallback)
    train_bimamba(X_train_norm, y_train, epochs=50)

    # 4. Decision Transformer
    train_decision_transformer(X_train_norm, y_train, epochs=50)

    # 5. Meta-Learner
    train_meta_learner(X_train_norm, y_train, mean, std, epochs=50)

    total_time = time.time() - total_start

    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Total time: {total_time/60:.1f} minutes")
    logger.info(f"Architecture: {'BiMambaSSM (real SSM)' if MAMBA_SSM_AVAILABLE else 'TransformerMamba (fallback)'}")

    logger.info("\nSaved models:")
    for f in MODELS_DIR.glob('*'):
        size = f.stat().st_size / 1024
        logger.info(f"  {f.name}: {size:.1f} KB")

    logger.info("\n" + "="*60)
    logger.info("TO DOWNLOAD:")
    logger.info("="*60)
    logger.info(f"zip -r models.zip {MODELS_DIR}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Sovereign V5 with Mamba-SSM')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to training data pickle')
    args = parser.parse_args()

    if args.data:
        DATA_PATH = Path(args.data)
        if not DATA_PATH.is_absolute():
            DATA_PATH = PROJECT_ROOT / args.data

    main()
