import numpy as np
from collections import deque
from typing import Dict


class BiasMonitor:
    """Runtime bias monitoring for predictions and agent actions.

    Maintains a rolling buffer of recent predictions/actions per gender
    and flags when statistical disparities exceed thresholds.
    """

    def __init__(self, buffer_size: int = 100, dp_threshold: float = 0.05):
        self.buffer_size = buffer_size
        self.dp_threshold = dp_threshold
        self._pred_buffer = {0: deque(maxlen=buffer_size), 1: deque(maxlen=buffer_size)}
        self._action_buffer = {0: deque(maxlen=buffer_size), 1: deque(maxlen=buffer_size)}
        self._latest_flag = False

    def check_prediction(self, mortality_prob: float, gender: int) -> Dict:
        """Check a single prediction for bias against running statistics."""
        gender = int(gender)
        if gender not in self._pred_buffer:
            gender = 0

        self._pred_buffer[gender].append(mortality_prob)

        # Compute running demographic parity
        if len(self._pred_buffer[0]) >= 5 and len(self._pred_buffer[1]) >= 5:
            mean_0 = np.mean(list(self._pred_buffer[0]))
            mean_1 = np.mean(list(self._pred_buffer[1]))
            dp_diff = abs(mean_1 - mean_0)
            flagged = dp_diff > self.dp_threshold
            self._latest_flag = flagged
            return {
                'dp_diff': float(dp_diff),
                'mean_prob_female': float(mean_0),
                'mean_prob_male': float(mean_1),
                'fairness_flag': flagged,
                'n_samples': {'female': len(self._pred_buffer[0]),
                              'male': len(self._pred_buffer[1])},
            }

        return {
            'dp_diff': None,
            'fairness_flag': False,
            'message': 'Insufficient samples for bias assessment',
        }

    def check_action(self, action_type: str, gender: int) -> Dict:
        """Track agent action distribution by gender."""
        gender = int(gender)
        if gender not in self._action_buffer:
            gender = 0

        self._action_buffer[gender].append(action_type)

        if len(self._action_buffer[0]) >= 5 and len(self._action_buffer[1]) >= 5:
            # Check if action distributions differ
            actions_0 = list(self._action_buffer[0])
            actions_1 = list(self._action_buffer[1])

            unique_actions = set(actions_0 + actions_1)
            max_diff = 0.0
            for action in unique_actions:
                rate_0 = actions_0.count(action) / len(actions_0)
                rate_1 = actions_1.count(action) / len(actions_1)
                max_diff = max(max_diff, abs(rate_1 - rate_0))

            return {
                'max_action_disparity': float(max_diff),
                'action_flag': max_diff > self.dp_threshold,
            }

        return {'action_flag': False, 'message': 'Insufficient samples'}

    def get_fairness_flag(self) -> bool:
        return self._latest_flag

    def reset(self):
        for k in self._pred_buffer:
            self._pred_buffer[k].clear()
        for k in self._action_buffer:
            self._action_buffer[k].clear()
        self._latest_flag = False
