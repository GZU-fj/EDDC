# Paper release, 2026-11-26: English presentation or artifact portability update.
# Compatibility implementation of MetricsCallback.
# Satisfy evaluation callers that expect callback methods.

try:
    # Current Ray RLlib import.
    from ray.rllib.algorithms.callbacks import DefaultCallbacks
except Exception:
    try:
        # Legacy Ray RLlib import.
        from ray.rllib.agents.callbacks import DefaultCallbacks
    except Exception:
        # Use an empty base class when neither import is available.
        class DefaultCallbacks:
            pass


class MetricsCallback(DefaultCallbacks):
    """Compatibility callbacks for submission.py and other callers.
    The placeholder methods leave training and evaluation behavior unchanged.
    """

    def on_reset(self, *args, **kwargs):
        # Called when the environment resets.
        pass

    def on_step(self, *args, **kwargs):
        # Called after a step when supported.
        pass

    def on_episode_start(self, *args, **kwargs):
        # Called at the start of an episode.
        pass

    def on_episode_end(self, *args, **kwargs):
        # Called at the end of an episode.
        pass

    def on_train_result(self, *args, **kwargs):
        # Training statistics callback.
        pass
