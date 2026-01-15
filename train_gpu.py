#!/usr/bin/env python3
"""
Sovereign V5 - GPU Training Script
===================================
Trains all 5 ML models efficiently on RTX 4090.

FIXES: The original Mamba used a sequential Python for-loop in _ssm_scan()
which couldn't parallelize on GPU. This script replaces it with a
Transformer-based architecture with equivalent capacity that runs fast on GPU.

Models trained:
1. MAE (MaskedAutoencoder) - 100 epochs - Self-supervised pre-training
2. HireVAE - 100 epochs - Market regime detection
3. TransformerMamba - 50 epochs - REPLACES slow SSM with parallel attention
4. Decision Transformer - 50 epochs - Offline RL for trading
5. Meta-Learner - 50 epochs - Attention-based ensemble

Usage:
    python train_gpu.py

Outputs (in models/ folder):
    - mae_encoder.pt
    - hirevae.pt + hirevae_norm.npz
    - mamba.pt
    - dt.pt
    - meta.pt
"""

import os
import sys
import math
import pickle
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

# Import EnhancedFeatureEngineer for consistent feature engineering
# This ensures training uses the SAME features as inference
from data.enhanced_feature_engineer import EnhancedFeatureEngineer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger('TrainGPU')

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / 'training_data_69f.pkl'  # Default to 69-feature data
MODELS_DIR = PROJECT_ROOT / 'models'

# Training configuration - input_size will be set dynamically from data
CONFIG = {
    'seq_len': 50,
    'batch_size': 256,
    'input_size': 69,  # 69 features from EnhancedFeatureEngineer (updated dynamically)
    'd_model': 128,
    'n_heads': 4,
    'n_layers': 4,
    'dropout': 0.1,
    'num_regimes': 4,
    'num_classes': 3,  # Sell/Hold/Buy
    'val_split': 0.2,  # 20% validation
    'patience': 10,  # Early stopping patience
    'warmup_epochs': 5,  # LR warmup epochs
}


# =============================================================================
# TRAINING UTILITIES
# =============================================================================

class EarlyStopping:
    """Early stopping with patience and best model restoration."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.best_state = None
        self.early_stop = False

    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def restore_best(self, model: nn.Module):
        """Restore best model weights."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
            logger.info(f"Restored best model (score: {self.best_score:.6f})")


class WarmupCosineScheduler:
    """Learning rate scheduler with linear warmup and cosine decay."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
        self.current_epoch = 0

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            # Linear warmup
            scale = self.current_epoch / self.warmup_epochs
        else:
            # Cosine decay
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1 + math.cos(math.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = max(self.min_lr, base_lr * scale)

    def get_lr(self) -> float:
        return self.optimizer.param_groups[0]['lr']


def validate_model(model: nn.Module, val_loader: DataLoader, criterion, model_type: str = 'classifier') -> Dict[str, float]:
    """Run validation and return metrics."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in val_loader:
            if model_type == 'mae':
                batch_x = batch[0].to(DEVICE)
                _, _, loss = model(batch_x)
                total_loss += loss.item()
            elif model_type == 'hirevae':
                batch_x = batch[0].to(DEVICE)
                outputs = model(batch_x)
                losses = model.loss(batch_x, outputs, beta=1.0)
                total_loss += losses['total'].item()
            elif model_type == 'mamba':
                batch_x, batch_y = batch[0].to(DEVICE), batch[1].to(DEVICE)
                logits, _ = model(batch_x)
                loss = criterion(logits, batch_y)
                total_loss += loss.item()
                correct += (logits.argmax(dim=-1) == batch_y).sum().item()
                total += batch_y.size(0)
            elif model_type == 'dt':
                batch_states = batch[0].to(DEVICE)
                batch_actions = batch[1].to(DEVICE)
                batch_rtg = batch[2].to(DEVICE)
                timesteps = torch.arange(batch_states.size(1), device=DEVICE).unsqueeze(0).expand(batch_states.size(0), -1)
                logits = model(batch_states, batch_actions, batch_rtg, timesteps)
                loss = criterion(logits[:, :-1].reshape(-1, 3), batch_actions[:, 1:].reshape(-1))
                total_loss += loss.item()
            elif model_type == 'meta':
                batch_market = batch[0].to(DEVICE)
                batch_preds = batch[1].to(DEVICE)
                batch_regime = batch[2].to(DEVICE)
                batch_target = batch[3].to(DEVICE)
                outputs = model(batch_market, batch_preds, batch_regime)
                loss = F.mse_loss(outputs['direction'], batch_target)
                total_loss += loss.item()

    n_batches = len(val_loader)
    metrics = {'loss': total_loss / max(n_batches, 1)}

    if total > 0:
        metrics['accuracy'] = 100.0 * correct / total

    model.train()
    return metrics


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

class PatchEmbedding(nn.Module):
    """Convert time series into patches."""
    def __init__(self, input_size: int, patch_size: int, d_model: int):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Linear(input_size * patch_size, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        num_patches = T // self.patch_size
        x = x[:, :num_patches * self.patch_size, :]
        x = x.reshape(B, num_patches, self.patch_size * C)
        return self.norm(self.proj(x))


class TransformerBlock(nn.Module):
    """Transformer block with pre-norm."""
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


class MaskedAutoencoder(nn.Module):
    """MAE for self-supervised pre-training."""
    def __init__(
        self,
        input_size: int = 69,
        seq_len: int = 50,
        patch_size: int = 5,
        d_model: int = 128,
        encoder_layers: int = 4,
        decoder_layers: int = 2,
        n_heads: int = 4,
        mask_ratio: float = 0.25,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_size = input_size
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.d_model = d_model
        self.mask_ratio = mask_ratio
        self.num_patches = seq_len // patch_size

        self.patch_embed = PatchEmbedding(input_size, patch_size, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        self.encoder = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout) for _ in range(encoder_layers)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)

        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.decoder_embed = nn.Linear(d_model, d_model)
        self.decoder_pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)

        self.decoder = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout) for _ in range(decoder_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)
        self.recon_head = nn.Linear(d_model, input_size * patch_size)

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

    def random_masking(self, x: torch.Tensor):
        B, N, D = x.shape
        num_mask = int(N * self.mask_ratio)
        num_keep = N - num_mask

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :num_keep]
        x_visible = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))

        mask = torch.ones(B, N, device=x.device, dtype=torch.bool)
        mask.scatter_(1, ids_keep, False)

        return x_visible, mask, ids_restore

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        patches = self.patch_embed(x) + self.pos_embed

        visible, mask, ids_restore = self.random_masking(patches)

        for block in self.encoder:
            visible = block(visible)
        visible = self.encoder_norm(visible)

        num_keep = visible.shape[1]
        decoder_input = torch.zeros(B, self.num_patches, self.d_model, device=x.device)

        ids_keep = ids_restore[:, :num_keep]
        decoder_input.scatter_(1, ids_keep.unsqueeze(-1).expand(-1, -1, self.d_model), visible)

        mask_expanded = mask.unsqueeze(-1).expand(-1, -1, self.d_model)
        decoder_input = decoder_input.masked_fill(mask_expanded, 0) + \
                       self.mask_token.expand(B, self.num_patches, -1).masked_fill(~mask_expanded, 0)

        decoder_input = self.decoder_embed(decoder_input) + self.decoder_pos_embed

        for block in self.decoder:
            decoder_input = block(decoder_input)
        decoded = self.decoder_norm(decoder_input)

        recon = self.recon_head(decoded)
        recon_len = self.num_patches * self.patch_size
        x_recon = recon.reshape(B, recon_len, self.input_size)

        target = x[:, :recon_len, :]
        mask_full = mask.unsqueeze(-1).expand(-1, -1, self.patch_size).reshape(B, -1)

        masked_recon = x_recon[mask_full]
        masked_target = target[mask_full]

        if masked_recon.numel() > 0:
            loss = F.mse_loss(masked_recon, masked_target)
        else:
            loss = torch.tensor(0.0, device=x.device)

        return x_recon, mask, loss

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed(x) + self.pos_embed
        for block in self.encoder:
            patches = block(patches)
        return self.encoder_norm(patches)


class HireVAE(nn.Module):
    """Hierarchical Regime-Switch VAE for regime detection."""
    def __init__(
        self,
        input_size: int = 69,
        hidden_size: int = 128,
        latent_size: int = 32,
        num_regimes: int = 4,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_regimes = num_regimes
        self.regime_names = ['bull_volatile', 'bull_quiet', 'bear_volatile', 'bear_quiet']

        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )

        self.regime_head = nn.Linear(hidden_size, num_regimes)
        self.mu_heads = nn.ModuleList([nn.Linear(hidden_size, latent_size) for _ in range(num_regimes)])
        self.logvar_heads = nn.ModuleList([nn.Linear(hidden_size, latent_size) for _ in range(num_regimes)])

        self.regime_embedding = nn.Embedding(num_regimes, hidden_size)
        self.decoder = nn.Sequential(
            nn.Linear(latent_size + hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, input_size),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        h = self.encoder(x)

        regime_logits = self.regime_head(h)
        regime_probs = F.softmax(regime_logits, dim=-1)
        regime = torch.argmax(regime_probs, dim=-1)

        mus = torch.stack([head(h) for head in self.mu_heads], dim=1)
        logvars = torch.stack([head(h) for head in self.logvar_heads], dim=1)

        mu = (regime_probs.unsqueeze(-1) * mus).sum(dim=1)
        logvar = (regime_probs.unsqueeze(-1) * logvars).sum(dim=1)

        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std

        regime_emb = self.regime_embedding(regime)
        x_recon = self.decoder(torch.cat([z, regime_emb], dim=-1))

        return {
            'regime_probs': regime_probs,
            'regime': regime,
            'z': z,
            'mu': mu,
            'logvar': logvar,
            'x_recon': x_recon,
        }

    def loss(self, x: torch.Tensor, outputs: Dict, beta: float = 1.0):
        recon_loss = F.mse_loss(outputs['x_recon'], x)
        kl_loss = -0.5 * torch.mean(1 + outputs['logvar'] - outputs['mu'].pow(2) - outputs['logvar'].exp())
        entropy = -(outputs['regime_probs'] * torch.log(outputs['regime_probs'] + 1e-10)).sum(dim=-1).mean()
        total = recon_loss + beta * kl_loss - 0.1 * entropy
        return {'total': total, 'recon': recon_loss, 'kl': kl_loss, 'entropy': entropy}


class TransformerMamba(nn.Module):
    """
    GPU-OPTIMIZED REPLACEMENT FOR MAMBA
    ===================================
    The original Mamba used a sequential SSM scan that couldn't parallelize on GPU.
    This version uses bidirectional Transformers with equivalent capacity:
    - Same depth (4 layers each direction = 8 total)
    - Same hidden dimension (128)
    - Same output format (direction logits + confidence)

    The attention mechanism is O(n²) but PARALLELIZES on GPU, making it
    MUCH faster than O(n) sequential scan for practical sequence lengths.

    On RTX 4090: ~15 minutes for 50 epochs vs hours for original Mamba.
    """
    def __init__(
        self,
        input_size: int = 69,
        d_model: int = 128,
        n_heads: int = 4,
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

        # Forward Transformer (replaces forward Mamba layers)
        self.forward_layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.forward_norm = nn.LayerNorm(d_model)

        # Backward Transformer (replaces backward Mamba layers)
        self.backward_layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.backward_norm = nn.LayerNorm(d_model)

        # Output (2*d_model due to bidirectional concatenation)
        self.output_norm = nn.LayerNorm(d_model * 2)
        self.dropout = nn.Dropout(dropout)

        # Direction head (Sell/Hold/Buy)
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

        # Regime embedding for conditioning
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

        # Forward pass (parallel on GPU!)
        h_fwd = h
        for layer in self.forward_layers:
            h_fwd = layer(h_fwd)
        h_fwd = self.forward_norm(h_fwd)

        # Backward pass (parallel on GPU!)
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


class CausalTransformerBlock(nn.Module):
    """Transformer block with causal masking."""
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

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)

        ln_x = self.ln1(x)
        attn_out, _ = self.attn(ln_x, ln_x, ln_x, attn_mask=causal_mask)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class DecisionTransformer(nn.Module):
    """Decision Transformer for offline RL trading."""
    def __init__(
        self,
        state_dim: int = 69,
        action_dim: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        max_length: int = 20,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.max_length = max_length

        self.state_embed = nn.Linear(state_dim, d_model)
        self.action_embed = nn.Embedding(action_dim, d_model)
        self.return_embed = nn.Linear(1, d_model)
        self.pos_embed = nn.Embedding(max_length, d_model)
        self.type_embed = nn.Embedding(3, d_model)

        self.transformer = nn.ModuleList([
            CausalTransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])

        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.action_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, action_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, states, actions, returns_to_go, timesteps):
        B, T, _ = states.shape

        state_emb = self.state_embed(states)
        action_emb = self.action_embed(actions)
        return_emb = self.return_embed(returns_to_go)
        pos_emb = self.pos_embed(timesteps)

        type_return = self.type_embed(torch.zeros_like(timesteps))
        type_state = self.type_embed(torch.ones_like(timesteps))
        type_action = self.type_embed(torch.full_like(timesteps, 2))

        return_tokens = return_emb + pos_emb + type_return
        state_tokens = state_emb + pos_emb + type_state
        action_tokens = action_emb + pos_emb + type_action

        tokens = torch.stack([return_tokens, state_tokens, action_tokens], dim=2)
        tokens = tokens.reshape(B, 3 * T, self.d_model)
        tokens = self.dropout(tokens)

        for block in self.transformer:
            tokens = block(tokens)

        tokens = self.ln(tokens)
        state_tokens = tokens[:, 1::3, :]

        return self.action_head(state_tokens)


class AttentionMetaLearner(nn.Module):
    """Meta-learner that combines predictions using attention."""
    def __init__(
        self,
        market_dim: int = 69,
        num_models: int = 4,
        num_regimes: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.market_dim = market_dim
        self.num_models = num_models
        self.num_regimes = num_regimes
        self.d_model = d_model
        self.model_names = ['hirevae', 'mamba', 'dt', 'ppo']

        self.market_proj = nn.Sequential(
            nn.Linear(market_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.pred_proj = nn.Sequential(
            nn.Linear(2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.regime_embed = nn.Embedding(num_regimes, d_model)

        self.combiner = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
        )

        self.pred_head = nn.Linear(d_model // 2, 3)  # direction, confidence, uncertainty
        self.model_bias = nn.Parameter(torch.zeros(num_models))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, market_state, model_predictions, regime):
        B = market_state.shape[0]

        market_emb = self.market_proj(market_state).unsqueeze(1)
        pred_emb = self.pred_proj(model_predictions)

        attn_out, attn_weights = self.attn(market_emb, pred_emb, pred_emb)
        attn_out = attn_out.squeeze(1)

        weights = attn_weights.squeeze(1)
        biased_weights = weights + F.softmax(self.model_bias, dim=0)
        weights = F.softmax(biased_weights, dim=-1)

        regime_emb = self.regime_embed(regime)
        combined = torch.cat([attn_out, regime_emb], dim=-1)
        hidden = self.combiner(combined)

        output = self.pred_head(hidden)
        direction = torch.tanh(output[:, 0])
        confidence = torch.sigmoid(output[:, 1])
        uncertainty = F.softplus(output[:, 2])

        return {
            'direction': direction,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'weights': weights,
        }


# =============================================================================
# DATA GENERATION (if training_data.pkl doesn't exist)
# =============================================================================

SYMBOLS = ['XAUUSD', 'XAGUSD', 'NAS100', 'UK100', 'SPX500', 'EURUSD', 'BTCUSD', 'ETHUSD']

def generate_synthetic_data(symbols: List[str], bars_per_symbol: int = 17520) -> Dict:
    """Generate 2 years of H1 synthetic data (24*365*2 = 17520 bars)."""
    logger.info(f"Generating synthetic data for {len(symbols)} symbols...")

    data = {}

    for symbol in symbols:
        np.random.seed(hash(symbol) % 2**32)

        # Base parameters by symbol type
        if symbol in ['XAUUSD', 'XAGUSD']:
            base_price = 2000 if 'XAU' in symbol else 25
            volatility = 0.015
        elif symbol in ['BTCUSD', 'ETHUSD']:
            base_price = 45000 if 'BTC' in symbol else 2500
            volatility = 0.025
        elif symbol in ['NAS100', 'UK100', 'SPX500']:
            base_price = 15000
            volatility = 0.012
        else:
            base_price = 1.10
            volatility = 0.008

        # Generate with regime switching
        prices = [base_price]
        regime = 0

        for i in range(bars_per_symbol - 1):
            if np.random.random() < 0.02:
                regime = np.random.randint(0, 4)

            drift = [0.0002, -0.0002, 0.0001, -0.0001][regime]
            ret = drift + volatility * np.random.randn()
            prices.append(prices[-1] * (1 + ret))

        prices = np.array(prices)

        # Generate OHLCV
        noise = volatility * 0.3
        open_prices = prices * (1 + noise * np.random.randn(len(prices)))
        high_prices = prices * (1 + abs(noise * np.random.randn(len(prices))))
        low_prices = prices * (1 - abs(noise * np.random.randn(len(prices))))
        volume = np.random.randint(1000, 10000, len(prices)).astype(float)

        # Ensure high >= close >= low
        high_prices = np.maximum.reduce([open_prices, high_prices, prices])
        low_prices = np.minimum.reduce([open_prices, low_prices, prices])

        data[symbol] = {
            'open': open_prices,
            'high': high_prices,
            'low': low_prices,
            'close': prices,
            'volume': volume,
        }
        logger.info(f"  {symbol}: {len(prices)} bars")

    return data


def add_features(data: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate 69 features using EnhancedFeatureEngineer for consistency with inference.

    This ensures training and inference use IDENTICAL feature engineering:
    - Price features (8): returns, log_returns, ranges, shadows, body_size, price_position
    - Momentum features (13): EMA ratios, MACD (normalized), RSI, ROC, momentum (percentage)
    - Volatility features (12): ATR (normalized), Bollinger Bands, rolling vol
    - Volume features (6): volume_sma, volume_ratio, OBV (normalized), vpt
    - Wavelet features (23): db4 level 5 decomposition (approx + 5 detail levels)
    - Microstructure features (3): spread_normalized, gk_vol, parkinson_vol
    - Statistical features (4): skew, kurtosis, autocorr_1, autocorr_5

    IMPORTANT: All features are now BOUNDED (no raw price differences, no cumulative sums).
    """
    all_features = []
    all_labels = []

    # Initialize feature engineer with default parameters
    engineer = EnhancedFeatureEngineer(
        fast_period=8,
        slow_period=21,
        signal_period=9,
        atr_period=14,
        wavelet='db4',
        wavelet_levels=5,
    )

    for symbol, d in data.items():
        # Convert dict to DataFrame for EnhancedFeatureEngineer
        df = pd.DataFrame({
            'open': d['open'],
            'high': d['high'],
            'low': d['low'],
            'close': d['close'],
            'volume': d['volume'],
        })

        # Generate features using the SAME engineer used in inference
        # include_wavelet=True if enough data (>256 bars), else False
        include_wavelet = len(df) >= 256
        df_features = engineer.engineer_features(df, include_wavelet=include_wavelet)

        # Get feature columns (exclude OHLCV)
        exclude_cols = {'open', 'high', 'low', 'close', 'volume', 'tick_volume', 'time', 'spread', 'real_volume'}
        feature_cols = [c for c in df_features.columns if c not in exclude_cols]

        # Extract features as numpy array
        features = df_features[feature_cols].values

        # Labels: future returns (1-bar ahead)
        close = d['close']
        labels = np.concatenate([np.diff(close) / (close[:-1] + 1e-10), [0]])

        # Align labels with features (dropna in engineer_features may have removed rows)
        # The features start after warmup period due to rolling calculations
        n_features = len(features)
        n_original = len(close)
        start_idx = n_original - n_features
        labels = labels[start_idx:]

        # Remove NaN/Inf from features
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        all_features.append(features)
        all_labels.append(labels)

        logger.debug(f"  {symbol}: {len(features)} samples, {features.shape[1]} features")

    X = np.concatenate(all_features, axis=0).astype(np.float32)
    y = np.concatenate(all_labels, axis=0).astype(np.float32)

    logger.info(f"Total samples: {len(X):,}, Features: {X.shape[1]}")
    logger.info(f"Feature names: {feature_cols[:5]}... (showing first 5)")

    return X, y


def create_training_data():
    """Generate training_data.pkl if it doesn't exist."""
    if DATA_PATH.exists():
        logger.info(f"Found existing {DATA_PATH}")
        return

    logger.info("Creating training_data.pkl from synthetic data...")

    # Generate synthetic data
    data = generate_synthetic_data(SYMBOLS, bars_per_symbol=17520)  # 2 years H1

    # Add features
    X, y = add_features(data)

    # Split train/test (80/20)
    split_idx = int(len(X) * 0.8)
    train_data = {'features': X[:split_idx], 'labels': y[:split_idx]}
    test_data = {'features': X[split_idx:], 'labels': y[split_idx:]}

    # Save as pickle
    with open(DATA_PATH, 'wb') as f:
        pickle.dump({'train': train_data, 'test': test_data}, f)

    logger.info(f"Saved {DATA_PATH}")


# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================

def load_training_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load training data from pickle file."""
    # Create if doesn't exist
    create_training_data()

    logger.info(f"Loading data from {DATA_PATH}...")

    with open(DATA_PATH, 'rb') as f:
        data = pickle.load(f)

    train_data = data['train']
    test_data = data['test']

    # Columns to exclude (non-feature columns)
    EXCLUDE_COLS = {
        'time', 'datetime', 'date', 'timestamp',
        'open', 'high', 'low', 'close', 'volume',
        'tick_volume', 'spread', 'real_volume',
        'symbol', 'timeframe', 'future_return', 'future_direction'
    }

    def extract_features_labels(df):
        """Extract numeric features and labels from dataframe."""
        if isinstance(df, pd.DataFrame):
            # Calculate returns from close prices
            if 'close' in df.columns:
                close = df['close'].values
                returns = np.zeros(len(close))
                returns[1:] = (close[1:] - close[:-1]) / (close[:-1] + 1e-10)
                labels = returns
            elif 'future_return' in df.columns:
                labels = df['future_return'].values
            else:
                labels = np.zeros(len(df))

            # Drop non-feature columns
            feature_cols = [c for c in df.columns if c.lower() not in EXCLUDE_COLS]

            # Also drop any non-numeric columns
            numeric_cols = []
            for col in feature_cols:
                if pd.api.types.is_numeric_dtype(df[col]):
                    numeric_cols.append(col)

            if not numeric_cols:
                # Fallback: select all numeric columns excluding OHLCV
                all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
                numeric_cols = [c for c in all_numeric if c.lower() not in EXCLUDE_COLS]

            if numeric_cols:
                features = df[numeric_cols].values
            else:
                # Last resort: use all numeric
                features = df.select_dtypes(include=[np.number]).values

            return features, labels
        else:
            # Numpy array
            if df.shape[1] > 52:
                return df[:, :52], df[:, -1]
            else:
                return df, np.zeros(len(df))

    # Handle different data formats
    if isinstance(train_data, dict):
        # Check if it's our new format with 'features' and 'labels' keys
        if 'features' in train_data:
            X_train = train_data['features']
            y_train = train_data['labels']
            X_test = test_data['features']
            y_test = test_data['labels']
        else:
            # Legacy format: dict of symbol -> dataframe
            train_features = []
            train_labels = []
            test_features = []
            test_labels = []

            for symbol, df in train_data.items():
                features, labels = extract_features_labels(df)
                train_features.append(features)
                train_labels.append(labels)
                logger.info(f"  {symbol} train: {features.shape}, returns range: [{labels.min():.4f}, {labels.max():.4f}]")

            for symbol, df in test_data.items():
                features, labels = extract_features_labels(df)
                test_features.append(features)
                test_labels.append(labels)

            X_train = np.concatenate(train_features, axis=0)
            y_train = np.concatenate(train_labels, axis=0)
            X_test = np.concatenate(test_features, axis=0)
            y_test = np.concatenate(test_labels, axis=0)
    else:
        # Array format
        X_train, y_train = extract_features_labels(train_data)
        X_test, y_test = extract_features_labels(test_data)

    # Dynamically set input_size from data
    actual_features = X_train.shape[1]
    CONFIG['input_size'] = actual_features
    logger.info(f"Setting input_size = {actual_features} (from data)")

    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

    return X_train.astype(np.float32), y_train.astype(np.float32), \
           X_test.astype(np.float32), y_test.astype(np.float32)


def create_sequences(X: np.ndarray, y: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create sequences for temporal models."""
    sequences = []
    labels = []

    for i in range(len(X) - seq_len):
        sequences.append(X[i:i+seq_len])
        labels.append(y[i+seq_len-1])

    return np.array(sequences), np.array(labels)


def normalize_data(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize data with mean/std from training set."""
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0) + 1e-8

    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    # Replace NaN/Inf
    X_train_norm = np.nan_to_num(X_train_norm, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_norm = np.nan_to_num(X_test_norm, nan=0.0, posinf=0.0, neginf=0.0)

    return X_train_norm, X_test_norm, mean, std


def create_direction_labels(y: np.ndarray, threshold: float = 0.001) -> np.ndarray:
    """
    Convert returns to direction labels (0=sell, 1=hold, 2=buy).

    Thresholds:
    - Class 0 (sell): ret < -threshold
    - Class 1 (hold): -threshold <= ret <= threshold
    - Class 2 (buy): ret > threshold
    """
    labels = np.ones(len(y), dtype=np.int64)  # Default hold
    labels[y < -threshold] = 0  # Sell
    labels[y > threshold] = 2   # Buy

    # Print distribution
    counts = np.bincount(labels, minlength=3)
    total = len(labels)
    logger.info(f"Label distribution: Sell={counts[0]} ({100*counts[0]/total:.1f}%), "
                f"Hold={counts[1]} ({100*counts[1]/total:.1f}%), "
                f"Buy={counts[2]} ({100*counts[2]/total:.1f}%)")

    return labels


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================

def train_mae(X_train: np.ndarray, epochs: int = 100) -> MaskedAutoencoder:
    """Train Masked Autoencoder with validation and early stopping."""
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

    # Create train/val split
    full_dataset = TensorDataset(torch.FloatTensor(sequences))
    val_size = int(len(full_dataset) * CONFIG['val_split'])
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    logger.info(f"Starting training with early stopping (patience={CONFIG['patience']})...")
    sys.stdout.flush()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = WarmupCosineScheduler(optimizer, CONFIG['warmup_epochs'], epochs)
    early_stopping = EarlyStopping(patience=CONFIG['patience'], mode='min')

    model.train()
    start = time.time()
    best_val_loss = float('inf')

    for epoch in range(epochs):
        total_loss = 0
        num_batches = len(train_loader)

        for batch_idx, (batch,) in enumerate(train_loader):
            batch = batch.to(DEVICE)
            _, _, loss = model(batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            # Print progress every 50 batches
            if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
                print(f"\r  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{num_batches} | Loss: {loss.item():.4f}", end="", flush=True)

        scheduler.step()

        # Validation
        val_metrics = validate_model(model, val_loader, None, model_type='mae')
        val_loss = val_metrics['loss']

        avg_loss = total_loss / num_batches
        elapsed = time.time() - start
        lr = scheduler.get_lr()

        print(f"\r  Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"LR: {lr:.2e} | Time: {elapsed:.1f}s" + " "*10)
        sys.stdout.flush()

        # Early stopping check
        if early_stopping(val_loss, model):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    # Restore best model
    early_stopping.restore_best(model)

    # Save
    save_path = MODELS_DIR / 'mae_encoder.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'input_size': CONFIG['input_size'],
            'seq_len': seq_len,
            'd_model': CONFIG['d_model'],
        },
        'best_val_loss': best_val_loss,
    }, save_path)
    logger.info(f"Saved: {save_path} (best val loss: {best_val_loss:.4f})")

    return model


def train_hirevae(X_train: np.ndarray, mean: np.ndarray, std: np.ndarray, epochs: int = 100) -> HireVAE:
    """Train HireVAE for regime detection with validation and early stopping."""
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

    # Create train/val split
    full_dataset = TensorDataset(torch.FloatTensor(X_train))
    val_size = int(len(full_dataset) * CONFIG['val_split'])
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    logger.info(f"Starting training with early stopping (patience={CONFIG['patience']})...")
    sys.stdout.flush()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = WarmupCosineScheduler(optimizer, CONFIG['warmup_epochs'], epochs)
    early_stopping = EarlyStopping(patience=CONFIG['patience'], mode='min')

    model.train()
    start = time.time()
    best_val_loss = float('inf')

    for epoch in range(epochs):
        total_loss = 0
        beta = min(1.0, epoch / 20)  # KL warmup
        num_batches = len(train_loader)

        for batch_idx, (batch,) in enumerate(train_loader):
            batch = batch.to(DEVICE)
            outputs = model(batch)
            losses = model.loss(batch, outputs, beta=beta)

            optimizer.zero_grad()
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += losses['total'].item()

            if (batch_idx + 1) % 50 == 0 or batch_idx == 0:
                print(f"\r  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{num_batches} | Loss: {losses['total'].item():.4f}", end="", flush=True)

        scheduler.step()

        # Validation
        val_metrics = validate_model(model, val_loader, None, model_type='hirevae')
        val_loss = val_metrics['loss']

        avg_loss = total_loss / num_batches
        elapsed = time.time() - start
        lr = scheduler.get_lr()

        print(f"\r  Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"LR: {lr:.2e} | Time: {elapsed:.1f}s" + " "*10)
        sys.stdout.flush()

        # Early stopping check
        if early_stopping(val_loss, model):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    # Restore best model
    early_stopping.restore_best(model)

    # Save model
    save_path = MODELS_DIR / 'hirevae.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'input_size': CONFIG['input_size'],
            'hidden_size': CONFIG['d_model'],
            'latent_size': 32,
            'num_regimes': CONFIG['num_regimes'],
        },
        'best_val_loss': best_val_loss,
    }, save_path)
    logger.info(f"Saved: {save_path} (best val loss: {best_val_loss:.4f})")

    # Save normalization
    norm_path = MODELS_DIR / 'hirevae_norm.npz'
    np.savez(norm_path, mean=mean, std=std)
    logger.info(f"Saved: {norm_path}")

    return model


def train_mamba(X_train: np.ndarray, y_train: np.ndarray, epochs: int = 50) -> TransformerMamba:
    """Train TransformerMamba with validation and early stopping."""
    logger.info("\n" + "="*60)
    logger.info("Training TransformerMamba - GPU-Optimized Temporal Model")
    logger.info("="*60)
    logger.info("(Replaces slow sequential SSM with parallel Transformers)")

    seq_len = CONFIG['seq_len']
    sequences, labels = create_sequences(X_train, y_train, seq_len)
    direction_labels = create_direction_labels(labels)

    logger.info(f"Sequences: {sequences.shape}, Labels distribution: {np.bincount(direction_labels)}")

    model = TransformerMamba(
        input_size=CONFIG['input_size'],
        d_model=CONFIG['d_model'],
        n_heads=CONFIG['n_heads'],
        n_layers=CONFIG['n_layers'],
        seq_len=seq_len,
        num_classes=CONFIG['num_classes'],
        num_regimes=CONFIG['num_regimes'],
    ).to(DEVICE)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create train/val split
    full_dataset = TensorDataset(
        torch.FloatTensor(sequences),
        torch.LongTensor(direction_labels)
    )
    val_size = int(len(full_dataset) * CONFIG['val_split'])
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    logger.info(f"Starting training with early stopping (patience={CONFIG['patience']})...")
    sys.stdout.flush()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = WarmupCosineScheduler(optimizer, CONFIG['warmup_epochs'], epochs)
    early_stopping = EarlyStopping(patience=CONFIG['patience'], mode='max')

    # Class weights for imbalanced data
    class_counts = np.bincount(direction_labels, minlength=3)
    class_weights = torch.FloatTensor(1.0 / (class_counts + 1)).to(DEVICE)
    class_weights = class_weights / class_weights.sum()
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model.train()
    start = time.time()
    best_val_acc = 0

    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        num_batches = len(train_loader)

        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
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

            if (batch_idx + 1) % 100 == 0 or batch_idx == 0:
                print(f"\r  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{num_batches} | Loss: {loss.item():.4f}", end="", flush=True)

        scheduler.step()

        # Validation
        val_metrics = validate_model(model, val_loader, criterion, model_type='mamba')
        val_acc = val_metrics.get('accuracy', 0)
        val_loss = val_metrics['loss']

        avg_loss = total_loss / num_batches
        train_acc = 100.0 * correct / total
        elapsed = time.time() - start
        lr = scheduler.get_lr()

        print(f"\r  Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | LR: {lr:.2e} | Time: {elapsed:.1f}s" + " "*10)
        sys.stdout.flush()

        # Early stopping check
        if early_stopping(val_acc, model):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

        if val_acc > best_val_acc:
            best_val_acc = val_acc

    # Restore best model
    early_stopping.restore_best(model)

    # Save
    save_path = MODELS_DIR / 'mamba.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'input_size': CONFIG['input_size'],
            'd_model': CONFIG['d_model'],
            'n_heads': CONFIG['n_heads'],
            'n_layers': CONFIG['n_layers'],
            'seq_len': seq_len,
            'num_classes': CONFIG['num_classes'],
            'num_regimes': CONFIG['num_regimes'],
        },
        'best_val_accuracy': best_val_acc,
    }, save_path)
    logger.info(f"Saved: {save_path} (best val acc: {best_val_acc:.1f}%)")

    return model


def train_decision_transformer(X_train: np.ndarray, y_train: np.ndarray, epochs: int = 50) -> DecisionTransformer:
    """Train Decision Transformer with validation and early stopping."""
    logger.info("\n" + "="*60)
    logger.info("Training Decision Transformer - Offline RL")
    logger.info("="*60)

    context_len = 20

    # Create trajectory data
    states = []
    actions = []
    returns_to_go = []

    direction_labels = create_direction_labels(y_train)

    for i in range(len(X_train) - context_len):
        state_seq = X_train[i:i+context_len]
        action_seq = direction_labels[i:i+context_len]

        # Calculate returns-to-go (future cumulative return)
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

    # Create train/val split
    full_dataset = TensorDataset(
        torch.FloatTensor(states),
        torch.LongTensor(actions),
        torch.FloatTensor(returns_to_go).unsqueeze(-1),
    )
    val_size = int(len(full_dataset) * CONFIG['val_split'])
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    logger.info(f"Starting training with early stopping (patience={CONFIG['patience']})...")
    sys.stdout.flush()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = WarmupCosineScheduler(optimizer, CONFIG['warmup_epochs'], epochs)
    early_stopping = EarlyStopping(patience=CONFIG['patience'], mode='min')
    criterion = nn.CrossEntropyLoss()

    model.train()
    start = time.time()
    best_val_loss = float('inf')

    for epoch in range(epochs):
        total_loss = 0
        num_batches = len(train_loader)

        for batch_idx, (batch_states, batch_actions, batch_rtg) in enumerate(train_loader):
            batch_states = batch_states.to(DEVICE)
            batch_actions = batch_actions.to(DEVICE)
            batch_rtg = batch_rtg.to(DEVICE)
            timesteps = torch.arange(context_len, device=DEVICE).unsqueeze(0).expand(batch_states.size(0), -1)

            logits = model(batch_states, batch_actions, batch_rtg, timesteps)

            # Predict next action from state
            loss = criterion(logits[:, :-1].reshape(-1, 3), batch_actions[:, 1:].reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0 or batch_idx == 0:
                print(f"\r  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{num_batches} | Loss: {loss.item():.4f}", end="", flush=True)

        scheduler.step()

        # Validation
        val_metrics = validate_model(model, val_loader, criterion, model_type='dt')
        val_loss = val_metrics['loss']

        avg_loss = total_loss / num_batches
        elapsed = time.time() - start
        lr = scheduler.get_lr()

        print(f"\r  Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"LR: {lr:.2e} | Time: {elapsed:.1f}s" + " "*10)
        sys.stdout.flush()

        # Early stopping check
        if early_stopping(val_loss, model):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    # Restore best model
    early_stopping.restore_best(model)

    # Save
    save_path = MODELS_DIR / 'dt.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'state_dim': CONFIG['input_size'],
            'action_dim': CONFIG['num_classes'],
            'd_model': CONFIG['d_model'],
            'n_heads': CONFIG['n_heads'],
            'n_layers': CONFIG['n_layers'],
            'max_length': context_len,
        },
        'best_val_loss': best_val_loss,
    }, save_path)
    logger.info(f"Saved: {save_path} (best val loss: {best_val_loss:.4f})")

    return model


def train_meta_learner(X_train: np.ndarray, y_train: np.ndarray, mean: np.ndarray, std: np.ndarray, epochs: int = 50) -> AttentionMetaLearner:
    """Train Attention Meta-Learner with validation and early stopping."""
    logger.info("\n" + "="*60)
    logger.info("Training Meta-Learner - Attention-Based Ensemble")
    logger.info("="*60)

    direction_labels = create_direction_labels(y_train)
    direction_float = (direction_labels - 1).astype(np.float32)  # -1, 0, 1

    # Simulate model predictions (random for training, will use real models in inference)
    num_samples = len(X_train)
    num_models = 4

    # Create fake predictions (direction + confidence for each model)
    np.random.seed(42)  # Reproducible
    fake_predictions = np.random.randn(num_samples, num_models, 2).astype(np.float32)
    fake_predictions[:, :, 0] = np.tanh(fake_predictions[:, :, 0])  # direction: -1 to 1
    fake_predictions[:, :, 1] = 1 / (1 + np.exp(-fake_predictions[:, :, 1]))  # confidence: 0 to 1

    # Random regime assignments
    regimes = np.random.randint(0, 4, size=num_samples).astype(np.int64)

    model = AttentionMetaLearner(
        market_dim=CONFIG['input_size'],
        num_models=num_models,
        num_regimes=CONFIG['num_regimes'],
        d_model=64,
        n_heads=CONFIG['n_heads'],
    ).to(DEVICE)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create train/val split
    full_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(fake_predictions),
        torch.LongTensor(regimes),
        torch.FloatTensor(direction_float),
    )
    val_size = int(len(full_dataset) * CONFIG['val_split'])
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    logger.info(f"Starting training with early stopping (patience={CONFIG['patience']})...")
    sys.stdout.flush()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = WarmupCosineScheduler(optimizer, CONFIG['warmup_epochs'], epochs)
    early_stopping = EarlyStopping(patience=CONFIG['patience'], mode='min')

    model.train()
    start = time.time()
    best_val_loss = float('inf')

    for epoch in range(epochs):
        total_loss = 0
        num_batches = len(train_loader)

        for batch_idx, (batch_market, batch_preds, batch_regime, batch_target) in enumerate(train_loader):
            batch_market = batch_market.to(DEVICE)
            batch_preds = batch_preds.to(DEVICE)
            batch_regime = batch_regime.to(DEVICE)
            batch_target = batch_target.to(DEVICE)

            outputs = model(batch_market, batch_preds, batch_regime)

            # Direction loss
            loss = F.mse_loss(outputs['direction'], batch_target)

            # Weight entropy regularization
            weights = outputs['weights']
            entropy = -(weights * torch.log(weights + 1e-10)).sum(dim=-1).mean()
            loss = loss - 0.1 * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0 or batch_idx == 0:
                print(f"\r  Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{num_batches} | Loss: {loss.item():.4f}", end="", flush=True)

        scheduler.step()

        # Validation
        val_metrics = validate_model(model, val_loader, None, model_type='meta')
        val_loss = val_metrics['loss']

        avg_loss = total_loss / num_batches
        elapsed = time.time() - start
        lr = scheduler.get_lr()

        print(f"\r  Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"LR: {lr:.2e} | Time: {elapsed:.1f}s" + " "*10)
        sys.stdout.flush()

        # Early stopping check
        if early_stopping(val_loss, model):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss

    # Restore best model
    early_stopping.restore_best(model)

    # Save
    save_path = MODELS_DIR / 'meta.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'config': {
            'market_dim': CONFIG['input_size'],
            'num_models': num_models,
            'num_regimes': CONFIG['num_regimes'],
            'd_model': 64,
            'n_heads': CONFIG['n_heads'],
        },
        'best_val_loss': best_val_loss,
    }, save_path)
    logger.info(f"Saved: {save_path} (best val loss: {best_val_loss:.4f})")

    # Save normalization
    norm_path = MODELS_DIR / 'meta_norm.npz'
    np.savez(norm_path, mean=mean, std=std)
    logger.info(f"Saved: {norm_path}")

    return model


# =============================================================================
# MAIN
# =============================================================================

def main():
    logger.info("="*60)
    logger.info("SOVEREIGN V5 - GPU TRAINING PIPELINE")
    logger.info("="*60)
    logger.info(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA: {torch.version.cuda}")
    logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Create models directory
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {MODELS_DIR}")

    # Check for data file
    if not DATA_PATH.exists():
        logger.error(f"Training data not found: {DATA_PATH}")
        logger.info("Please ensure training_data.pkl exists with 'train' and 'test' keys")
        sys.exit(1)

    # Load data
    X_train, y_train, X_test, y_test = load_training_data()

    # Normalize
    X_train_norm, X_test_norm, mean, std = normalize_data(X_train, X_test)

    logger.info(f"\n" + "="*60)
    logger.info(f"FEATURE CONFIGURATION")
    logger.info(f"="*60)
    logger.info(f"Feature count: {X_train.shape[1]} (CONFIG['input_size'] = {CONFIG['input_size']})")
    logger.info(f"Train samples: {len(X_train):,}")
    logger.info(f"Test samples: {len(X_test):,}")

    # Print returns statistics to verify labels will be correct
    logger.info(f"\nReturns statistics:")
    logger.info(f"  Min: {y_train.min():.6f}")
    logger.info(f"  Max: {y_train.max():.6f}")
    logger.info(f"  Mean: {y_train.mean():.6f}")
    logger.info(f"  Std: {y_train.std():.6f}")
    logger.info(f"  Non-zero: {np.sum(y_train != 0):,} / {len(y_train):,}")

    total_start = time.time()

    # Check which models already exist
    mae_exists = (MODELS_DIR / 'mae_encoder.pt').exists()
    hirevae_exists = (MODELS_DIR / 'hirevae.pt').exists()

    # 1. MAE - 100 epochs (skip if exists)
    if mae_exists:
        logger.info("\n" + "="*60)
        logger.info("SKIPPING MAE - Already trained (mae_encoder.pt exists)")
        logger.info("="*60)
    else:
        train_mae(X_train_norm, epochs=100)

    # 2. HireVAE - 100 epochs (skip if exists)
    if hirevae_exists:
        logger.info("\n" + "="*60)
        logger.info("SKIPPING HireVAE - Already trained (hirevae.pt exists)")
        logger.info("="*60)
    else:
        train_hirevae(X_train_norm, mean, std, epochs=100)

    # 3. TransformerMamba (fixed!) - 50 epochs
    train_mamba(X_train_norm, y_train, epochs=50)

    # 4. Decision Transformer - 50 epochs
    train_decision_transformer(X_train_norm, y_train, epochs=50)

    # 5. Meta-Learner - 50 epochs
    train_meta_learner(X_train_norm, y_train, mean, std, epochs=50)

    total_time = time.time() - total_start

    # Summary
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE")
    logger.info("="*60)
    logger.info(f"Total time: {total_time/60:.1f} minutes")

    logger.info("\nSaved models:")
    for f in MODELS_DIR.glob('*'):
        size = f.stat().st_size / 1024
        logger.info(f"  {f.name}: {size:.1f} KB")

    logger.info("\n" + "="*60)
    logger.info("TO DOWNLOAD MODELS:")
    logger.info("="*60)
    logger.info(f"zip -r models.zip {MODELS_DIR}")
    logger.info("Then download models.zip from RunPod")


def create_features_from_raw_ohlcv(raw_data_path: Path) -> Path:
    """
    Load raw OHLCV data and generate features using EnhancedFeatureEngineer.

    Args:
        raw_data_path: Path to pickle file with raw OHLCV data

    Returns:
        Path to the generated features file (training_data_69f.pkl)
    """
    logger.info(f"Loading raw OHLCV from {raw_data_path}...")

    with open(raw_data_path, 'rb') as f:
        raw_data = pickle.load(f)

    # Extract metadata if present
    metadata = raw_data.pop('metadata', {})
    logger.info(f"Metadata: {metadata}")

    # Initialize EnhancedFeatureEngineer (same as live trading)
    engineer = EnhancedFeatureEngineer(
        fast_period=8,
        slow_period=21,
        signal_period=9,
        atr_period=14,
        wavelet='db4',
        wavelet_levels=5,
    )

    all_features = []
    all_labels = []
    feature_names = None

    for symbol, df in raw_data.items():
        if not isinstance(df, pd.DataFrame):
            continue

        logger.info(f"Processing {symbol} ({len(df)} bars)...")

        try:
            # Ensure lowercase column names
            df.columns = [c.lower() for c in df.columns]

            # Generate features using EnhancedFeatureEngineer
            df_features = engineer.engineer_features(df.copy(), include_wavelet=True)

            # Get feature names
            current_names = engineer.get_feature_names()
            if feature_names is None:
                feature_names = current_names
                logger.info(f"  Generated {len(feature_names)} features")

            # Extract features matrix
            features = df_features[feature_names].values

            # Generate labels (forward returns)
            close_prices = df_features['close'].values
            labels = np.zeros(len(close_prices), dtype=np.float32)
            labels[:-1] = (close_prices[1:] - close_prices[:-1]) / (close_prices[:-1] + 1e-10)

            # Remove NaN/Inf
            valid_mask = ~(np.isnan(features).any(axis=1) | np.isinf(features).any(axis=1))
            features = features[valid_mask]
            labels = labels[valid_mask]

            all_features.append(features.astype(np.float32))
            all_labels.append(labels)

            logger.info(f"  {symbol}: {len(features)} samples, returns [{labels.min():.6f}, {labels.max():.6f}]")

        except Exception as e:
            logger.error(f"  Failed to process {symbol}: {e}")
            continue

    if not all_features:
        raise ValueError("No features generated from raw data")

    # Concatenate all data
    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)

    logger.info(f"\nTotal: {len(X)} samples, {X.shape[1]} features")

    # Train/test split (80/20 temporal)
    split_idx = int(len(X) * 0.8)
    train_data = {'features': X[:split_idx], 'labels': y[:split_idx]}
    test_data = {'features': X[split_idx:], 'labels': y[split_idx:]}

    # Save as training_data_69f.pkl
    output_data = {
        'train': train_data,
        'test': test_data,
        'feature_names': feature_names,
        'metadata': {
            'source': str(raw_data_path),
            'created_at': pd.Timestamp.now().isoformat(),
            'feature_count': len(feature_names),
            'total_samples': len(X),
        }
    }

    output_path = DATA_PATH
    with open(output_path, 'wb') as f:
        pickle.dump(output_data, f)

    logger.info(f"Saved features to {output_path}")

    return output_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train Sovereign V5 ML models on GPU')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to training data pickle (default: training_data_69f.pkl)')
    parser.add_argument('--raw-data', type=str, default=None,
                       help='Path to raw OHLCV pickle (generates features before training)')
    args = parser.parse_args()

    # Handle raw OHLCV data - generate features first
    if args.raw_data:
        raw_path = Path(args.raw_data)
        if not raw_path.is_absolute():
            raw_path = PROJECT_ROOT / args.raw_data
        if raw_path.exists():
            logger.info(f"Raw OHLCV data provided: {raw_path}")
            create_features_from_raw_ohlcv(raw_path)
        else:
            logger.error(f"Raw data file not found: {raw_path}")
            sys.exit(1)

    # Handle pre-processed data path
    if args.data:
        DATA_PATH = Path(args.data)
        if not DATA_PATH.is_absolute():
            DATA_PATH = PROJECT_ROOT / args.data

    main()
