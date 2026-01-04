"""
Experience Buffer - Stores trading experiences for continuous learning.

Thread-safe, persistent, rolling window buffer for ML training.
"""

import json
import threading
import logging
from pathlib import Path
from collections import deque
from dataclasses import dataclass, asdict, field
from typing import Optional, List, Dict, Any
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Experience:
    """Single trading experience for learning."""
    timestamp: str
    symbol: str
    state: List[float]  # Market features at entry
    action: int  # 0=HOLD, 1=BUY, 2=SELL
    reward: float  # Realized PnL
    next_state: List[float]  # Features at exit
    done: bool  # Episode ended
    metadata: Dict[str, Any] = field(default_factory=dict)  # Extra info

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'Experience':
        """Create from dictionary."""
        return cls(**data)


class ExperienceBuffer:
    """
    Thread-safe experience replay buffer with persistence.

    Features:
    - Rolling window (FIFO when max_size reached)
    - Automatic persistence every N experiences
    - Thread-safe for concurrent access
    - Sampling methods for training
    - Filtering by symbol/time/outcome
    """

    def __init__(
        self,
        max_size: int = 10000,
        save_path: str = "storage/experiences",
        auto_save_interval: int = 100
    ):
        """
        Initialize experience buffer.

        Args:
            max_size: Maximum number of experiences to store
            save_path: Directory for persistence
            auto_save_interval: Save to disk every N experiences
        """
        self.max_size = max_size
        self.buffer: deque = deque(maxlen=max_size)
        self.save_path = Path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)
        self.auto_save_interval = auto_save_interval
        self.lock = threading.Lock()
        self._experiences_since_save = 0

        # Statistics
        self.total_added = 0
        self.total_positive = 0
        self.total_negative = 0

        # Load existing experiences
        self._load()
        logger.info(f"ExperienceBuffer initialized with {len(self.buffer)} experiences")

    def add(self, experience: Experience) -> None:
        """
        Add experience to buffer.

        Thread-safe. Auto-saves periodically.
        """
        with self.lock:
            self.buffer.append(experience)
            self.total_added += 1
            self._experiences_since_save += 1

            # Track statistics
            if experience.reward > 0:
                self.total_positive += 1
            elif experience.reward < 0:
                self.total_negative += 1

            # Auto-save
            if self._experiences_since_save >= self.auto_save_interval:
                self._save()
                self._experiences_since_save = 0

    def add_from_trade(
        self,
        symbol: str,
        entry_state: np.ndarray,
        action: int,
        exit_state: np.ndarray,
        pnl: float,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Convenience method to add experience from trade data.

        Args:
            symbol: Trading symbol
            entry_state: Market features at trade entry
            action: Trade action (0=HOLD, 1=BUY, 2=SELL)
            exit_state: Market features at trade exit
            pnl: Realized profit/loss
            metadata: Additional trade info
        """
        experience = Experience(
            timestamp=datetime.now().isoformat(),
            symbol=symbol,
            state=entry_state.tolist() if hasattr(entry_state, 'tolist') else list(entry_state),
            action=action,
            reward=float(pnl),
            next_state=exit_state.tolist() if hasattr(exit_state, 'tolist') else list(exit_state),
            done=False,
            metadata=metadata or {}
        )
        self.add(experience)

    def sample(self, batch_size: int) -> List[Experience]:
        """
        Random sample for training.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            List of randomly sampled experiences
        """
        with self.lock:
            if len(self.buffer) == 0:
                return []

            size = min(batch_size, len(self.buffer))
            indices = np.random.choice(len(self.buffer), size, replace=False)
            return [self.buffer[i] for i in indices]

    def sample_positive(self, batch_size: int) -> List[Experience]:
        """Sample only positive reward experiences."""
        with self.lock:
            positive = [e for e in self.buffer if e.reward > 0]
            if not positive:
                return []
            size = min(batch_size, len(positive))
            indices = np.random.choice(len(positive), size, replace=False)
            return [positive[i] for i in indices]

    def sample_balanced(self, batch_size: int) -> List[Experience]:
        """Sample balanced positive/negative experiences."""
        with self.lock:
            positive = [e for e in self.buffer if e.reward > 0]
            negative = [e for e in self.buffer if e.reward < 0]

            half = batch_size // 2
            pos_sample = np.random.choice(
                len(positive), min(half, len(positive)), replace=False
            ).tolist() if positive else []
            neg_sample = np.random.choice(
                len(negative), min(half, len(negative)), replace=False
            ).tolist() if negative else []

            result = [positive[i] for i in pos_sample] + [negative[i] for i in neg_sample]
            np.random.shuffle(result)
            return result

    def get_recent(self, n: int) -> List[Experience]:
        """
        Get most recent n experiences.

        Args:
            n: Number of recent experiences

        Returns:
            List of most recent experiences
        """
        with self.lock:
            return list(self.buffer)[-n:]

    def get_by_symbol(self, symbol: str, limit: int = 100) -> List[Experience]:
        """Get experiences for a specific symbol."""
        with self.lock:
            matching = [e for e in self.buffer if e.symbol == symbol]
            return matching[-limit:]

    def get_statistics(self) -> Dict[str, Any]:
        """Get buffer statistics."""
        with self.lock:
            rewards = [e.reward for e in self.buffer]

            if not rewards:
                return {
                    'size': 0,
                    'total_added': self.total_added,
                    'win_rate': 0.0,
                    'avg_reward': 0.0,
                    'std_reward': 0.0,
                }

            positive = sum(1 for r in rewards if r > 0)

            return {
                'size': len(self.buffer),
                'total_added': self.total_added,
                'win_rate': positive / len(rewards),
                'avg_reward': float(np.mean(rewards)),
                'std_reward': float(np.std(rewards)),
                'min_reward': float(np.min(rewards)),
                'max_reward': float(np.max(rewards)),
                'symbols': list(set(e.symbol for e in self.buffer)),
            }

    def clear(self) -> None:
        """Clear all experiences."""
        with self.lock:
            self.buffer.clear()
            self._save()
            logger.info("Experience buffer cleared")

    def _save(self) -> None:
        """Persist buffer to disk."""
        filepath = self.save_path / "experience_buffer.json"
        try:
            data = {
                'experiences': [e.to_dict() for e in self.buffer],
                'statistics': {
                    'total_added': self.total_added,
                    'total_positive': self.total_positive,
                    'total_negative': self.total_negative,
                    'saved_at': datetime.now().isoformat(),
                }
            }

            # Write to temp file first, then rename (atomic)
            temp_path = filepath.with_suffix('.tmp')
            with open(temp_path, 'w') as f:
                json.dump(data, f)
            temp_path.rename(filepath)

            logger.debug(f"Saved {len(self.buffer)} experiences to {filepath}")

        except Exception as e:
            logger.error(f"Failed to save experience buffer: {e}")

    def _load(self) -> None:
        """Load buffer from disk."""
        filepath = self.save_path / "experience_buffer.json"

        if not filepath.exists():
            logger.info("No existing experience buffer found")
            return

        try:
            with open(filepath, 'r') as f:
                data = json.load(f)

            # Load experiences
            experiences = data.get('experiences', data)  # Handle old format
            if isinstance(experiences, list):
                for item in experiences:
                    try:
                        self.buffer.append(Experience.from_dict(item))
                    except Exception as e:
                        logger.warning(f"Skipped malformed experience: {e}")

            # Load statistics
            stats = data.get('statistics', {})
            self.total_added = stats.get('total_added', len(self.buffer))
            self.total_positive = stats.get('total_positive', 0)
            self.total_negative = stats.get('total_negative', 0)

            logger.info(f"Loaded {len(self.buffer)} experiences from {filepath}")

        except Exception as e:
            logger.error(f"Failed to load experience buffer: {e}")

    def __len__(self) -> int:
        return len(self.buffer)

    def __repr__(self) -> str:
        return f"ExperienceBuffer(size={len(self.buffer)}, max={self.max_size})"
