"""
Decision Transformer for Trading
Frames RL as sequence modeling: predicts optimal actions given returns-to-go.

Key advantages over PPO alone:
- Works with offline data (no environment interaction needed)
- Better in sparse reward settings
- Handles long-term credit assignment naturally
- State-of-the-art on trading benchmarks (Sharpe 2.14)

Reference: ICAIF 2024 - "Decision Transformer for Trading"
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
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
    logger.warning("PyTorch not installed - Decision Transformer disabled")


if TORCH_AVAILABLE:

    class CausalSelfAttention(nn.Module):
        """Causal self-attention for autoregressive generation."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            assert d_model % n_heads == 0

            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.d_model = d_model

            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.proj = nn.Linear(d_model, d_model)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape

            # Compute Q, K, V
            qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]

            # Attention scores
            att = (q @ k.transpose(-2, -1)) * (self.d_head ** -0.5)

            # Causal mask (prevent attending to future tokens)
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(causal_mask, float('-inf'))

            att = F.softmax(att, dim=-1)
            att = self.dropout(att)

            # Apply attention to values
            y = (att @ v).transpose(1, 2).reshape(B, T, C)
            return self.proj(y)


    class TransformerBlock(nn.Module):
        """Transformer block with pre-norm (GPT-2 style)."""

        def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = CausalSelfAttention(d_model, n_heads, dropout)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x


    class DecisionTransformer(nn.Module):
        """
        Decision Transformer for Trading.

        Input sequence: (R_1, s_1, a_1, R_2, s_2, a_2, ..., R_t, s_t)
        Output: a_t (action prediction)

        Where:
        - R_t = Return-to-go (desired future return)
        - s_t = State (market features)
        - a_t = Action (sell/hold/buy)

        The model learns to predict actions that achieve the target return.
        """

        def __init__(
            self,
            state_dim: int = 80,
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
            self.n_heads = n_heads
            self.n_layers = n_layers
            self.max_length = max_length
            self.dropout_rate = dropout

            # Embeddings for each modality
            self.state_embed = nn.Linear(state_dim, d_model)
            self.action_embed = nn.Embedding(action_dim, d_model)
            self.return_embed = nn.Linear(1, d_model)

            # Positional embedding (shared across modalities)
            self.pos_embed = nn.Embedding(max_length, d_model)

            # Type embedding (0=return, 1=state, 2=action)
            self.type_embed = nn.Embedding(3, d_model)

            # Transformer blocks
            self.transformer = nn.ModuleList([
                TransformerBlock(d_model, n_heads, dropout)
                for _ in range(n_layers)
            ])

            self.ln = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)

            # Action prediction head
            self.action_head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, action_dim),
            )

            self._init_weights()

            params = sum(p.numel() for p in self.parameters())
            logger.info(f"Built DecisionTransformer: {params:,} parameters, "
                       f"d_model={d_model}, layers={n_layers}, heads={n_heads}")

        def _init_weights(self):
            """Initialize weights with truncated normal."""
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    nn.init.normal_(module.weight, std=0.02)
                elif isinstance(module, nn.LayerNorm):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

        def forward(
            self,
            states: torch.Tensor,
            actions: torch.Tensor,
            returns_to_go: torch.Tensor,
            timesteps: torch.Tensor,
        ) -> torch.Tensor:
            """
            Forward pass through the Decision Transformer.

            Args:
                states: Market features (B, T, state_dim)
                actions: Action indices (B, T)
                returns_to_go: Target returns (B, T, 1)
                timesteps: Position indices (B, T)

            Returns:
                action_logits: Predicted action logits (B, T, action_dim)
            """
            B, T, _ = states.shape

            # Embed each modality
            state_emb = self.state_embed(states)
            action_emb = self.action_embed(actions)
            return_emb = self.return_embed(returns_to_go)

            # Add positional embeddings
            pos_emb = self.pos_embed(timesteps)

            # Add type embeddings
            type_return = self.type_embed(torch.zeros_like(timesteps))
            type_state = self.type_embed(torch.ones_like(timesteps))
            type_action = self.type_embed(torch.full_like(timesteps, 2))

            # Combine embeddings for each modality
            return_tokens = return_emb + pos_emb + type_return
            state_tokens = state_emb + pos_emb + type_state
            action_tokens = action_emb + pos_emb + type_action

            # Interleave: R_1, s_1, a_1, R_2, s_2, a_2, ...
            tokens = torch.stack([return_tokens, state_tokens, action_tokens], dim=2)
            tokens = tokens.reshape(B, 3 * T, self.d_model)

            tokens = self.dropout(tokens)

            # Apply transformer blocks
            for block in self.transformer:
                tokens = block(tokens)

            tokens = self.ln(tokens)

            # Extract state positions (indices 1, 4, 7, ...) for action prediction
            # After seeing return and state, we predict action
            state_tokens = tokens[:, 1::3, :]

            return self.action_head(state_tokens)

        def predict_action(
            self,
            states: torch.Tensor,
            actions: torch.Tensor,
            returns_to_go: torch.Tensor,
            timesteps: torch.Tensor,
        ) -> Tuple[int, np.ndarray]:
            """
            Predict next action from sequence.

            Returns:
                action: Predicted action index
                probs: Action probabilities
            """
            self.eval()
            with torch.no_grad():
                logits = self.forward(states, actions, returns_to_go, timesteps)
                last_logits = logits[:, -1, :]
                probs = F.softmax(last_logits, dim=-1)
                action = torch.argmax(probs, dim=-1)

            return action.item(), probs.squeeze().cpu().numpy()

        def get_action(
            self,
            state: np.ndarray,
            target_return: float,
            context_states: Optional[np.ndarray] = None,
            context_actions: Optional[np.ndarray] = None,
            context_returns: Optional[np.ndarray] = None,
        ) -> Tuple[int, float]:
            """
            Get action for live trading with optional context.

            Args:
                state: Current state features (state_dim,)
                target_return: Desired return-to-go (e.g., 0.02 for 2%)
                context_states: Historical states (optional)
                context_actions: Historical actions (optional)
                context_returns: Historical returns-to-go (optional)

            Returns:
                action: Action index (0=sell, 1=hold, 2=buy)
                confidence: Probability of chosen action
            """
            self.eval()
            device = next(self.parameters()).device

            # Build sequence with context
            if context_states is not None and len(context_states) > 0:
                states = np.vstack([context_states, state.reshape(1, -1)])
                actions = np.append(context_actions, 1)  # 1=hold as placeholder
                returns = np.append(context_returns, target_return)
            else:
                states = state.reshape(1, -1)
                actions = np.array([1])  # Placeholder
                returns = np.array([target_return])

            # Truncate to max_length
            if len(states) > self.max_length:
                states = states[-self.max_length:]
                actions = actions[-self.max_length:]
                returns = returns[-self.max_length:]

            T = len(states)

            # Convert to tensors
            states_t = torch.FloatTensor(states).unsqueeze(0).to(device)
            actions_t = torch.LongTensor(actions).unsqueeze(0).to(device)
            returns_t = torch.FloatTensor(returns).unsqueeze(0).unsqueeze(-1).to(device)
            timesteps_t = torch.arange(T).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = self.forward(states_t, actions_t, returns_t, timesteps_t)
                probs = F.softmax(logits[0, -1], dim=-1)
                action = torch.argmax(probs).item()
                confidence = probs[action].item()

            return action, confidence

        def save(self, path: str):
            """Save model to file."""
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'state_dict': self.state_dict(),
                'config': {
                    'state_dim': self.state_dim,
                    'action_dim': self.action_dim,
                    'd_model': self.d_model,
                    'n_heads': self.n_heads,
                    'n_layers': self.n_layers,
                    'max_length': self.max_length,
                    'dropout': self.dropout_rate,
                }
            }, path)
            logger.info(f"Saved DecisionTransformer to {path}")

        @classmethod
        def load(cls, path: str) -> 'DecisionTransformer':
            """Load model from file."""
            state = torch.load(path, map_location='cpu')
            model = cls(**state['config'])
            model.load_state_dict(state['state_dict'])
            logger.info(f"Loaded DecisionTransformer from {path}")
            return model


    class DTAdapter:
        """
        Adapter for using Decision Transformer in the signal pipeline.
        Maintains context buffer for autoregressive prediction.
        """

        def __init__(self, model_path: str = None, target_return: float = 0.02):
            self.model = None
            self.target_return = target_return
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

            # Context buffer for autoregressive generation
            self.context_states = []
            self.context_actions = []
            self.context_returns = []
            self.max_context = 19  # Keep last 19 for total of 20

            if model_path and Path(model_path).exists():
                self.load(model_path)

        def load(self, path: str):
            """Load model from path."""
            self.model = DecisionTransformer.load(path)
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"DTAdapter loaded from {path}")

        def predict(self, features: np.ndarray) -> Dict:
            """
            Predict action from features.

            Args:
                features: Market features (state_dim,)

            Returns:
                Dictionary with action, action_name, confidence
            """
            if self.model is None:
                return {'action': 1, 'confidence': 0.5, 'action_name': 'hold'}

            action, confidence = self.model.get_action(
                state=features,
                target_return=self.target_return,
                context_states=np.array(self.context_states) if self.context_states else None,
                context_actions=np.array(self.context_actions) if self.context_actions else None,
                context_returns=np.array(self.context_returns) if self.context_returns else None,
            )

            action_names = ['sell', 'hold', 'buy']

            return {
                'action': action,
                'action_name': action_names[action],
                'confidence': confidence,
                'direction': -1.0 if action == 0 else (1.0 if action == 2 else 0.0),
            }

        def update_context(self, state: np.ndarray, action: int, reward: float):
            """
            Update context with new observation.

            Args:
                state: State features
                action: Taken action
                reward: Received reward
            """
            self.context_states.append(state)
            self.context_actions.append(action)

            # Calculate return-to-go (simplified: use target - cumulative reward)
            rtg = self.target_return - reward
            self.context_returns.append(rtg)

            # Truncate to max context
            if len(self.context_states) > self.max_context:
                self.context_states = self.context_states[-self.max_context:]
                self.context_actions = self.context_actions[-self.max_context:]
                self.context_returns = self.context_returns[-self.max_context:]

        def reset_context(self):
            """Reset context (e.g., at start of new trading day)."""
            self.context_states = []
            self.context_actions = []
            self.context_returns = []
            logger.debug("DTAdapter context reset")

        def set_target_return(self, target: float):
            """Set target return for conditioning."""
            self.target_return = target

        def is_ready(self) -> bool:
            """Check if model is loaded and ready."""
            return self.model is not None

        def get_status(self) -> Dict:
            """Get adapter status."""
            return {
                'model_loaded': self.model is not None,
                'target_return': self.target_return,
                'context_length': len(self.context_states),
                'max_context': self.max_context,
            }


else:
    # Stub classes when PyTorch not available
    class CausalSelfAttention:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for CausalSelfAttention. Install with: pip install torch")

    class TransformerBlock:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for TransformerBlock. Install with: pip install torch")

    class DecisionTransformer:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch required for DecisionTransformer. Install with: pip install torch")

    class DTAdapter:
        def __init__(self, *args, **kwargs):
            self.model = None

        def predict(self, features):
            return {'action': 1, 'action_name': 'hold', 'confidence': 0.5, 'direction': 0.0}

        def is_ready(self):
            return False
