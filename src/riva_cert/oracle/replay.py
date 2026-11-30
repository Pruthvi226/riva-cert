"""Budgeted clean-channel replay. The orchestrator owns the restricted labels."""
from collections.abc import Mapping


class ReplayOracle:
    def __init__(self, labels: Mapping[str, int], budget: int):
        if budget < 0:
            raise ValueError("Budget must be nonnegative")
        self._labels = dict(labels)
        self._budget = budget
        self._revealed: dict[str, int] = {}

    @property
    def spent(self) -> int:
        return len(self._revealed)

    def purchase(self, sample_id: str) -> int:
        if sample_id in self._revealed:
            raise ValueError("Identity-channel repeat purchases are disabled")
        if self.spent >= self._budget:
            raise ValueError("Annotation budget exhausted")
        if sample_id not in self._labels:
            raise ValueError("Sample is outside the replay pool")
        label = self._labels[sample_id]
        self._revealed[sample_id] = label
        return label
