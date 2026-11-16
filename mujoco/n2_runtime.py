"""Observe inherited BC loop, dispatch only actor-estimator training to N2.

Internal labelBC denotes the inherited bootstrap/MSE settings. The separate
estimator field in the technical report is authoritative; no baseline result
is relabeled as a N2 utility result. No frozen source is edited.
"""
from contextlib import contextmanager
import copy
import runtime as inherited
from canonical_trainer import Trainer
from n2_trainer import N2Trainer
from legacy_runtime import rng_state, bitwise_equal


@contextmanager
def selected_estimator(enabled):
    original = Trainer.train
    def dispatch(self, step, *batch):
        if not hasattr(self, '_n2_initial'):
            before = rng_state()
            self._n2_initial = copy.deepcopy((self.agent.state_dict(),self.optimizer.state_dict(),before,
                                            tuple(x.detach().cpu() for x in batch)))
            bitwise_equal(before,rng_state())
            self.enabled = bool(enabled)
            self.lower = self.context.envs.single_action_space.low.copy()
            self.upper = self.context.envs.single_action_space.high.copy()
            self.optimizer_steps = 0
            self.diagnostics = []
        if enabled:
            return N2Trainer.train(self,step,*batch)
        return original(self,step,*batch)
    Trainer.train = dispatch
    try:
        yield
    finally:
        Trainer.train = original


def run_case(directory, protocol, *, enabled, env_id, seed, prefix_rollouts=4):
    if protocol['settings']['BC']['clip_value_loss'] is not False:
        raise ValueError('BC means bootstrapON plus criticMSE')
    if protocol['settings']['BC']['time_limit_correction'] is not True:
        raise ValueError('BC bootstrap must stay enabled')
    with selected_estimator(enabled):
        result, context = inherited.run_case(directory,protocol,env_id=env_id,label='BC',seed=seed,
                  phase='validation',prefix_rollouts=prefix_rollouts,reference=False,capture=False)
    assert len(context.trainer.optimizer.param_groups)==1
    assert all(group['eps']==1e-8 for group in context.trainer.optimizer.param_groups)
    assert result['args']['clip_value_loss'] is False
    assert result['args']['max_grad_norm'] == .5
    assert context.optimizer_steps == prefix_rollouts*40
    if enabled:
        assert context.trainer.optimizer_steps == prefix_rollouts*40
        assert len(context.trainer.diagnostics) == prefix_rollouts*40
    return result, context
