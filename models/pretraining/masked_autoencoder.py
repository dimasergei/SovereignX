"""
Ti-MAE: Time-series Masked Autoencoder for Self-Supervised Pre-training
Pre-trains encoder on unlabeled market data before supervised fine-tuning.

Benefits:
- Learn robust representations without labels
- 10-30% improvement on downstream tasks
- Better generalization to new market conditions

Reference: "Ti-MAE: Self-Supervised Masked Time Series Autoencoders" (2023)
"""

import numpy as np
from typing import Tuple, Optional, Dict, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Check for PyTorch availability
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed - Masked Autoencoder disabled")


if TORCH_AVAILABLE:

    class PatchEmbedding(nn.Module):
        """Convert time series into patches for transformer processing."""

        def __init__(self, input_size: int, patch_size: int, d_model: int):
            super().__init__()
            self.patch_size = patch_size
            self.input_size = input_size
            self.proj = nn.Linear(input_size * patch_size, d_model)
            self.norm = nn.LayerNorm(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: (B, T, C) time series

            Returns:
                patches: (B, num_patches, d_model)
            """
            B, T, C = x.shape
            num_patches = T // self.patch_size

            # Reshape to patches
            x = x[:, :num_patches * self.patch_size, :]
            x = x.reshape(B, num_patches, self.patch_size * C)

            return self.norm(self.proj(x))


    class TransformerEncoderBlock(nn.Module):
        """Single transformer encoder block with pre-norm."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(
                d_model, n_heads, dropout=dropout, batch_first=True
            )
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )

        def forward(
            self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            # Self-attention with residual
            ln_x = self.ln1(x)
            attn_out, _ = self.attn(ln_x, ln_x, ln_x, key_padding_mask=mask)
            x = x + attn_out

            # MLP with residual
            x = x + self.mlp(self.ln2(x))

            return x


    class TransformerEncoder(nn.Module):
        """Stack of transformer encoder blocks."""

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            n_layers: int,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.layers = nn.ModuleList([
                TransformerEncoderBlock(d_model, n_heads, dropout)
                for _ in range(n_layers)
            ])
            self.ln = nn.LayerNorm(d_model)

        def forward(
            self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x, mask)
            return self.ln(x)


    class MaskedAutoencoder(nn.Module):
        """
        Masked Autoencoder for financial time series pre-training.

        Strategy:
        1. Randomly mask 15-40% of patches
        2. Encode visible patches
        3. Decode to reconstruct masked patches
        4. Transfer encoder to downstream Mamba/other models

        The encoder learns robust market representations without labels,
        which can then be fine-tuned for specific trading tasks.
        """

        def __init__(
            self,
            input_size: int = 80,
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
            self.encoder_layers = encoder_layers
            self.decoder_layers = decoder_layers
            self.n_heads = n_heads
            self.mask_ratio = mask_ratio
            self.dropout_rate = dropout
            self.num_patches = seq_len // patch_size

            # Patch embedding
            self.patch_embed = PatchEmbedding(input_size, patch_size, d_model)

            # Positional embedding (learnable)
            self.pos_embed = nn.Parameter(
                torch.randn(1, self.num_patches, d_model) * 0.02
            )

            # Encoder (will be transferred to downstream models)
            self.encoder = TransformerEncoder(
                d_model, n_heads, encoder_layers, dropout
            )

            # Mask token (learnable)
            self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

            # Decoder (lightweight, for pre-training only)
            self.decoder_embed = nn.Linear(d_model, d_model)
            self.decoder_pos_embed = nn.Parameter(
                torch.randn(1, self.num_patches, d_model) * 0.02
            )
            self.decoder = TransformerEncoder(
                d_model, n_heads, decoder_layers, dropout
            )

            # Reconstruction head
            self.recon_head = nn.Linear(d_model, input_size * patch_size)

            self._init_weights()

            params = sum(p.numel() for p in self.parameters())
            logger.info(
                f"Built MaskedAutoencoder: {params:,} params, "
                f"mask_ratio={mask_ratio}, patches={self.num_patches}"
            )

        def _init_weights(self):
            """Initialize weights with truncated normal."""
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.trunc_normal_(module.weight, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

        def random_masking(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Random masking of patches.

            Args:
                x: (B, N, D) patch embeddings

            Returns:
                x_visible: Unmasked patches (B, num_keep, D)
                mask: Boolean mask (B, N) - True = masked
                ids_restore: Indices to restore original order (B, N)
            """
            B, N, D = x.shape
            num_mask = int(N * self.mask_ratio)
            num_keep = N - num_mask

            # Random permutation per batch
            noise = torch.rand(B, N, device=x.device)
            ids_shuffle = torch.argsort(noise, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)

            # Keep first num_keep tokens
            ids_keep = ids_shuffle[:, :num_keep]
            x_visible = torch.gather(
                x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D)
            )

            # Create mask (True = masked)
            mask = torch.ones(B, N, device=x.device, dtype=torch.bool)
            mask.scatter_(1, ids_keep, False)

            return x_visible, mask, ids_restore

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Forward pass with masking and reconstruction.

            Args:
                x: (B, T, input_size) raw time series

            Returns:
                x_recon: (B, T', input_size) reconstructed series
                mask: (B, num_patches) which patches were masked
                loss: Reconstruction loss on masked patches
            """
            B = x.shape[0]

            # Patch embedding
            patches = self.patch_embed(x)  # (B, num_patches, d_model)
            patches = patches + self.pos_embed

            # Random masking
            visible, mask, ids_restore = self.random_masking(patches)

            # Encode visible patches only
            encoded = self.encoder(visible)

            # Prepare decoder input: insert mask tokens at masked positions
            # First create full sequence with mask tokens
            num_keep = visible.shape[1]
            num_mask = self.num_patches - num_keep

            # Create decoder input tensor
            decoder_input = torch.zeros(
                B, self.num_patches, self.d_model, device=x.device
            )

            # Place encoded tokens back at their original positions
            ids_keep = ids_restore[:, :num_keep]
            decoder_input.scatter_(
                1,
                ids_keep.unsqueeze(-1).expand(-1, -1, self.d_model),
                encoded,
            )

            # Fill masked positions with mask token
            mask_expanded = mask.unsqueeze(-1).expand(-1, -1, self.d_model)
            decoder_input = decoder_input.masked_fill(
                mask_expanded, 0
            ) + self.mask_token.expand(B, self.num_patches, -1).masked_fill(
                ~mask_expanded, 0
            )

            # Decode
            decoder_input = self.decoder_embed(decoder_input) + self.decoder_pos_embed
            decoded = self.decoder(decoder_input)

            # Reconstruct patches
            recon = self.recon_head(decoded)  # (B, num_patches, patch_size * input_size)

            # Reshape to original time series format
            recon_len = self.num_patches * self.patch_size
            x_recon = recon.reshape(B, recon_len, self.input_size)

            # Compute loss only on masked patches
            target = x[:, :recon_len, :]

            # Expand patch mask to full time resolution
            mask_full = mask.unsqueeze(-1).expand(-1, -1, self.patch_size)
            mask_full = mask_full.reshape(B, -1)  # (B, recon_len)

            # MSE loss on masked positions only
            masked_recon = x_recon[mask_full]
            masked_target = target[mask_full]

            if masked_recon.numel() > 0:
                loss = F.mse_loss(masked_recon, masked_target)
            else:
                loss = torch.tensor(0.0, device=x.device)

            return x_recon, mask, loss

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            """
            Encode without masking (for downstream use).

            Args:
                x: (B, T, input_size) time series

            Returns:
                encoded: (B, num_patches, d_model) patch representations
            """
            patches = self.patch_embed(x)
            patches = patches + self.pos_embed
            return self.encoder(patches)

        def get_encoder_state_dict(self) -> Dict:
            """Extract encoder weights for transfer to downstream models."""
            return {
                'patch_embed': self.patch_embed.state_dict(),
                'pos_embed': self.pos_embed.data,
                'encoder': self.encoder.state_dict(),
                'd_model': self.d_model,
                'input_size': self.input_size,
                'patch_size': self.patch_size,
                'num_patches': self.num_patches,
            }

        def save(self, path: str):
            """Save model to file."""
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'state_dict': self.state_dict(),
                'encoder_state_dict': self.get_encoder_state_dict(),
                'config': {
                    'input_size': self.input_size,
                    'seq_len': self.seq_len,
                    'patch_size': self.patch_size,
                    'd_model': self.d_model,
                    'encoder_layers': self.encoder_layers,
                    'decoder_layers': self.decoder_layers,
                    'n_heads': self.n_heads,
                    'mask_ratio': self.mask_ratio,
                    'dropout': self.dropout_rate,
                }
            }, path)
            logger.info(f"Saved MaskedAutoencoder to {path}")

        @classmethod
        def load(cls, path: str) -> 'MaskedAutoencoder':
            """Load model from file."""
            state = torch.load(path, map_location='cpu')
            model = cls(**state['config'])
            model.load_state_dict(state['state_dict'])
            logger.info(f"Loaded MaskedAutoencoder from {path}")
            return model


    class PretrainedEncoderAdapter:
        """
        Adapter to use pre-trained encoder weights in downstream models.

        This enables transfer learning from self-supervised pre-training
        to supervised fine-tuning on specific trading tasks.
        """

        def __init__(self, mae_path: str = None):
            self.encoder_weights = None
            self.config = None

            if mae_path and Path(mae_path).exists():
                self.load(mae_path)

        def load(self, path: str):
            """Load pre-trained encoder weights from MAE checkpoint."""
            state = torch.load(path, map_location='cpu')
            self.encoder_weights = state.get('encoder_state_dict', {})
            self.config = state.get('config', {})
            logger.info(
                f"Loaded pre-trained encoder from {path} "
                f"(d_model={self.config.get('d_model')}, "
                f"patches={self.encoder_weights.get('num_patches')})"
            )

        def transfer_to_model(
            self,
            model: nn.Module,
            strict: bool = False,
            prefix_mapping: Optional[Dict[str, str]] = None,
        ) -> int:
            """
            Transfer encoder weights to target model.

            Args:
                model: Target PyTorch model
                strict: If True, raise error on shape mismatch
                prefix_mapping: Optional mapping of weight names

            Returns:
                Number of weight tensors transferred
            """
            if not self.encoder_weights:
                logger.warning("No encoder weights loaded")
                return 0

            transferred = 0
            model_dict = model.state_dict()

            # Default prefixes to try
            prefixes = ['', 'encoder.', 'backbone.', 'feature_extractor.']

            for key, value in self.encoder_weights.items():
                if key in ['d_model', 'input_size', 'patch_size', 'num_patches']:
                    continue  # Skip config keys

                # Handle nested state dicts
                if isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        full_key = f"{key}.{sub_key}"
                        self._try_transfer(
                            full_key, sub_value, model_dict, prefixes
                        )
                        transferred += 1
                else:
                    if self._try_transfer(key, value, model_dict, prefixes):
                        transferred += 1

            model.load_state_dict(model_dict, strict=False)
            logger.info(f"Transferred {transferred} weight tensors to model")
            return transferred

        def _try_transfer(
            self,
            key: str,
            value: torch.Tensor,
            model_dict: Dict,
            prefixes: List[str],
        ) -> bool:
            """Try to transfer a single weight tensor."""
            for prefix in prefixes:
                full_key = prefix + key
                if full_key in model_dict:
                    if model_dict[full_key].shape == value.shape:
                        model_dict[full_key] = value
                        return True
                    else:
                        logger.debug(
                            f"Shape mismatch for {full_key}: "
                            f"{model_dict[full_key].shape} vs {value.shape}"
                        )
            return False

        def get_config(self) -> Dict:
            """Get pre-trained encoder config."""
            return self.config.copy() if self.config else {}

        def is_loaded(self) -> bool:
            """Check if encoder weights are loaded."""
            return self.encoder_weights is not None


    def pretrain_mae(
        data: np.ndarray,
        epochs: int = 100,
        batch_size: int = 64,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.05,
        mask_ratio: float = 0.25,
        d_model: int = 128,
        encoder_layers: int = 4,
        decoder_layers: int = 2,
        n_heads: int = 4,
        save_path: str = "storage/models/pretrained/mae_encoder.pt",
        warmup_epochs: int = 10,
    ) -> MaskedAutoencoder:
        """
        Pre-train MAE on unlabeled market data.

        Args:
            data: (N, T, features) market sequences - no labels needed
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Peak learning rate
            weight_decay: AdamW weight decay
            mask_ratio: Fraction of patches to mask (0.15-0.4)
            d_model: Transformer hidden dimension
            encoder_layers: Number of encoder layers
            decoder_layers: Number of decoder layers
            n_heads: Number of attention heads
            save_path: Where to save the model
            warmup_epochs: Linear warmup epochs

        Returns:
            Trained MaskedAutoencoder
        """
        from torch.utils.data import DataLoader, TensorDataset

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        seq_len = data.shape[1]
        input_size = data.shape[2]

        model = MaskedAutoencoder(
            input_size=input_size,
            seq_len=seq_len,
            mask_ratio=mask_ratio,
            d_model=d_model,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            n_heads=n_heads,
        ).to(device)

        dataset = TensorDataset(torch.FloatTensor(data))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
        )

        # Cosine schedule with warmup
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return epoch / warmup_epochs
            progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        logger.info(
            f"Pre-training MAE on {len(data)} sequences "
            f"({input_size} features, {seq_len} timesteps)"
        )
        logger.info(f"Using device: {device}")

        best_loss = float('inf')
        best_state = None

        model.train()
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0

            for (batch,) in loader:
                batch = batch.to(device)

                _, _, loss = model(batch)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            scheduler.step()
            avg_loss = total_loss / num_batches

            if avg_loss < best_loss:
                best_loss = avg_loss
                best_state = model.state_dict().copy()

            if (epoch + 1) % 20 == 0 or epoch == 0:
                lr = optimizer.param_groups[0]['lr']
                logger.info(
                    f"Pre-train Epoch {epoch+1}/{epochs}: "
                    f"Loss={avg_loss:.4f}, LR={lr:.2e}"
                )

        # Restore best model
        if best_state is not None:
            model.load_state_dict(best_state)

        model.save(save_path)
        logger.info(f"Best pre-training loss: {best_loss:.4f}")

        return model


else:
    # Stub classes when PyTorch not available
    class PatchEmbedding:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch required for PatchEmbedding. Install with: pip install torch"
            )

    class TransformerEncoder:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch required for TransformerEncoder. Install with: pip install torch"
            )

    class MaskedAutoencoder:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch required for MaskedAutoencoder. Install with: pip install torch"
            )

    class PretrainedEncoderAdapter:
        def __init__(self, *args, **kwargs):
            self.encoder_weights = None
            self.config = None

        def load(self, path):
            pass

        def transfer_to_model(self, model, strict=False):
            return 0

        def is_loaded(self):
            return False

    def pretrain_mae(*args, **kwargs):
        raise ImportError(
            "PyTorch required for pretrain_mae. Install with: pip install torch"
        )
