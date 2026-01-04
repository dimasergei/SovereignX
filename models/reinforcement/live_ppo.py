"""
Live PPO Updater - Learn from actual trade outcomes.

Unlike standard PPO which learns from simulated environments,
this learns from real trading results for continuous improvement.
"""

import logging
from typing import List, Tuple, Optional
from pathlib import Path
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)

# Check for PyTorch
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available for LivePPOUpdater")


class LivePPOUpdater:
    """
    Updates PPO policy from live trading outcomes.

    Features:
    - Experience accumulation from real trades
    - Batch policy updates
    - Conservative updates to prevent catastrophic forgetting
    - Performance tracking
    """

    def __init__(
        self,
        model_path: str,
        learning_rate: float = 1e-5,
        clip_range: float = 0.1,  # Conservative clip for live learning
        min_experiences_for_update: int = 50,
        update_epochs: int = 3,
        mini_batch_size: int = 32
    ):
        """
        Initialize live PPO updater.

        Args:
            model_path: Path to saved PPO model
            learning_rate: Learning rate (lower for stability)
            clip_range: PPO clip range (lower for conservative updates)
            min_experiences_for_update: Min experiences before update
            update_epochs: Number of PPO update epochs
            mini_batch_size: Batch size for updates
        """
        self.model_path = Path(model_path)
        self.lr = learning_rate
        self.clip_range = clip_range
        self.min_experiences = min_experiences_for_update
        self.update_epochs = update_epochs
        self.mini_batch_size = mini_batch_size

        # Experience accumulator
        self.pending_experiences: List[Tuple] = []

        # Performance tracking
        self.update_count = 0
        self.total_experiences_processed = 0
        self.avg_rewards: List[float] = []

        # Load model reference
        self.model = None
        self._load_model()

    def _load_model(self) -> bool:
        """Load PPO model from disk."""
        if not self.model_path.exists():
            logger.warning(f"PPO model not found at {self.model_path}")
            return False

        try:
            from stable_baselines3 import PPO
            self.model = PPO.load(str(self.model_path))
            logger.info(f"Loaded PPO model from {self.model_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to load PPO model: {e}")
            return False

    def add_experience(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> bool:
        """
        Add single experience from live trade.

        Args:
            state: Observation at trade entry
            action: Action taken (0=HOLD, 1=BUY, 2=SELL)
            reward: Realized reward (PnL)
            next_state: Observation at trade exit
            done: Whether episode ended

        Returns:
            True if update was triggered
        """
        self.pending_experiences.append((
            state.copy() if hasattr(state, 'copy') else np.array(state),
            action,
            reward,
            next_state.copy() if hasattr(next_state, 'copy') else np.array(next_state),
            done
        ))

        # Check if update should be triggered
        if len(self.pending_experiences) >= self.min_experiences:
            self._update_policy()
            return True

        return False

    def _update_policy(self) -> bool:
        """Perform PPO update from accumulated experiences."""
        if not TORCH_AVAILABLE:
            logger.error("PyTorch required for policy update")
            return False

        if len(self.pending_experiences) < self.min_experiences:
            return False

        if self.model is None:
            if not self._load_model():
                return False

        logger.info(f"Updating PPO from {len(self.pending_experiences)} live experiences")

        try:
            # Convert experiences to arrays
            states = np.array([e[0] for e in self.pending_experiences])
            actions = np.array([e[1] for e in self.pending_experiences])
            rewards = np.array([e[2] for e in self.pending_experiences])
            next_states = np.array([e[3] for e in self.pending_experiences])
            dones = np.array([e[4] for e in self.pending_experiences])

            # Track average reward
            avg_reward = rewards.mean()
            self.avg_rewards.append(avg_reward)

            # Compute advantages (simplified TD-error based)
            advantages = self._compute_advantages(states, rewards, next_states, dones)

            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Convert to tensors
            states_tensor = torch.FloatTensor(states)
            actions_tensor = torch.LongTensor(actions)
            advantages_tensor = torch.FloatTensor(advantages)

            # Get old log probabilities
            with torch.no_grad():
                old_log_probs = self._get_log_probs(states_tensor, actions_tensor)

            # PPO update loop
            for epoch in range(self.update_epochs):
                # Shuffle data
                indices = np.random.permutation(len(states))

                for start in range(0, len(states), self.mini_batch_size):
                    end = start + self.mini_batch_size
                    batch_indices = indices[start:end]

                    batch_states = states_tensor[batch_indices]
                    batch_actions = actions_tensor[batch_indices]
                    batch_advantages = advantages_tensor[batch_indices]
                    batch_old_log_probs = old_log_probs[batch_indices]

                    # Compute new log probs and policy loss
                    new_log_probs = self._get_log_probs(batch_states, batch_actions)

                    # Compute ratio
                    ratio = torch.exp(new_log_probs - batch_old_log_probs)

                    # Clipped surrogate objective
                    surr1 = ratio * batch_advantages
                    surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * batch_advantages

                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Update policy
                    self.model.policy.optimizer.zero_grad()
                    policy_loss.backward()

                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(self.model.policy.parameters(), 0.5)

                    self.model.policy.optimizer.step()

            # Save updated model
            self.model.save(str(self.model_path))

            # Update tracking
            self.update_count += 1
            self.total_experiences_processed += len(self.pending_experiences)

            logger.info(f"PPO policy updated (update #{self.update_count}), "
                       f"avg_reward={avg_reward:.4f}")

            # Clear buffer
            self.pending_experiences = []

            return True

        except Exception as e:
            logger.error(f"Live PPO update failed: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _get_log_probs(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Get log probabilities for state-action pairs."""
        try:
            # Use stable-baselines3 policy
            distribution = self.model.policy.get_distribution(states)
            log_probs = distribution.log_prob(actions)
            return log_probs
        except Exception as e:
            logger.error(f"Failed to get log probs: {e}")
            # Fallback: uniform log probs
            return torch.zeros(len(states))

    def _compute_advantages(
        self,
        states: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        gamma: float = 0.99
    ) -> np.ndarray:
        """
        Compute advantage estimates.

        Uses simplified TD-error based advantages for live learning.
        """
        try:
            # Get value estimates
            states_tensor = torch.FloatTensor(states)
            next_states_tensor = torch.FloatTensor(next_states)

            with torch.no_grad():
                values = self.model.policy.predict_values(states_tensor).numpy().flatten()
                next_values = self.model.policy.predict_values(next_states_tensor).numpy().flatten()

            # TD-error as advantage
            advantages = rewards + gamma * next_values * (1 - dones) - values

            return advantages

        except Exception as e:
            logger.warning(f"Value estimation failed, using rewards as advantages: {e}")
            # Fallback: use normalized rewards
            return rewards - rewards.mean()

    def force_update(self) -> bool:
        """Force an update regardless of experience count."""
        if len(self.pending_experiences) > 0:
            return self._update_policy()
        return False

    def get_statistics(self) -> dict:
        """Get updater statistics."""
        return {
            'pending_experiences': len(self.pending_experiences),
            'update_count': self.update_count,
            'total_experiences_processed': self.total_experiences_processed,
            'recent_avg_rewards': self.avg_rewards[-10:] if self.avg_rewards else [],
            'model_loaded': self.model is not None,
        }

    def predict(self, state: np.ndarray, deterministic: bool = True) -> int:
        """
        Get action prediction from current model.

        Args:
            state: Current observation
            deterministic: Use deterministic policy

        Returns:
            Predicted action
        """
        if self.model is None:
            logger.warning("Model not loaded, returning HOLD action")
            return 0

        action, _ = self.model.predict(state, deterministic=deterministic)
        return int(action)


class PPOExperienceCollector:
    """
    Collects experiences during live trading for PPO learning.

    Tracks state at entry, action taken, and reward at exit.
    """

    def __init__(self, live_ppo: LivePPOUpdater):
        """
        Initialize collector.

        Args:
            live_ppo: LivePPOUpdater instance
        """
        self.live_ppo = live_ppo
        self.pending_trades: dict = {}  # trade_id -> entry_state

    def on_trade_entry(self, trade_id: str, state: np.ndarray, action: int) -> None:
        """Record trade entry."""
        self.pending_trades[trade_id] = {
            'entry_state': state.copy(),
            'action': action,
            'entry_time': datetime.now()
        }

    def on_trade_exit(
        self,
        trade_id: str,
        exit_state: np.ndarray,
        pnl: float,
        done: bool = False
    ) -> None:
        """
        Record trade exit and send to PPO.

        Args:
            trade_id: Trade identifier
            exit_state: Market state at exit
            pnl: Realized profit/loss
            done: Whether episode ended
        """
        if trade_id not in self.pending_trades:
            logger.warning(f"Trade {trade_id} not found in pending trades")
            return

        trade_info = self.pending_trades.pop(trade_id)

        self.live_ppo.add_experience(
            state=trade_info['entry_state'],
            action=trade_info['action'],
            reward=pnl,
            next_state=exit_state,
            done=done
        )

    def get_pending_count(self) -> int:
        """Get number of pending trades."""
        return len(self.pending_trades)
