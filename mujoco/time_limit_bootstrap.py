"""Pure parent-side reward correction; callback supplies V on final observations.

Prototype only: this module does not alter an environment, record episode return,
normalize observations/rewards, or run optimization. The integration adapter must
call it after the canonical reward wrappers and preserve the original info dict.
"""
from typing import Callable, Mapping
import numpy as np


def correct_time_limit_rewards(rewards, terminated, truncated, info: Mapping,
                               value_fn: Callable, *, gamma: float, enabled: bool):
    rewards_array = np.asarray(rewards)
    terminal = np.asarray(terminated, dtype=bool)
    timeout = np.asarray(truncated, dtype=bool)
    if rewards_array.ndim != 1 or terminal.shape != rewards_array.shape or timeout.shape != rewards_array.shape:
        raise ValueError('Expected one reward and two flags per vector sub-environment')
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError('Invalid discount')
    if not np.isfinite(rewards_array).all():
        raise ValueError('Nonfinite input reward')
    selected = timeout & ~terminal
    bonus = np.zeros(rewards_array.shape, dtype=np.float64)
    metadata = {'enabled': enabled, 'pure_truncation_mask': selected.copy(),
                'value_eval_count': 0, 'bonus': bonus}
    if not enabled or not selected.any():
        return rewards, metadata
    if 'final_observation' not in info or '_final_observation' not in info:
        raise ValueError('Missing Gymnasium0.29.1 final observation or validity mask')
    valid = np.asarray(info['_final_observation'], dtype=bool)
    if valid.shape != selected.shape or not valid[selected].all():
        raise ValueError('Invalid final observation mask at pure truncation')
    finals = info['final_observation']
    if len(finals) != len(rewards_array):
        raise ValueError('Final observation vector length mismatch')
    indices = np.flatnonzero(selected)
    if any(finals[index] is None for index in indices):
        raise ValueError('Missing final observation at pure truncation')
    # Matches the canonical float32 critic input, without updating normalizers.
    observations = np.stack([np.asarray(finals[index], dtype=np.float32) for index in indices])
    if observations.ndim < 2 or not np.isfinite(observations).all():
        raise ValueError('Invalid final observation batch')
    # The callback must use deterministic get_value(), not action sampling.
    values = np.asarray(value_fn(observations), dtype=np.float64)
    if values.shape not in [(len(indices),), (len(indices), 1)]:
        raise ValueError('Expected one final-state value per selected transition')
    values = values.reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite final-state value')
    bonus[indices] = gamma * values
    corrected = rewards_array.astype(np.float64, copy=True)
    corrected += bonus
    if not np.isfinite(corrected).all():
        raise ValueError('Nonfinite corrected reward')
    metadata['value_eval_count'] = len(indices)
    return corrected, metadata
