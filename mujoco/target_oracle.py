"""Independent NumPy GAE oracle; float64 accumulation, float32 buffer semantics."""
import numpy as np


def gae_oracle(rewards, values, last_value, terminated, truncated, gamma, lam):
    rewards=np.asarray(rewards,dtype=np.float64);values=np.asarray(values,dtype=np.float64)
    done=np.asarray(terminated,dtype=bool)|np.asarray(truncated,dtype=bool)
    assert rewards.shape==values.shape==done.shape and rewards.ndim==2
    advantages=np.zeros_like(values);carry=np.zeros(values.shape[1],dtype=np.float64)
    for t in range(len(rewards)-1,-1,-1):
        following=last_value if t==len(rewards)-1 else values[t+1]
        mask=~done[t]
        residual=rewards[t]+gamma*np.asarray(following)*mask-values[t]
        carry=residual+gamma*lam*mask*carry
        advantages[t]=carry
    return advantages,advantages+values


def verify_rollout_targets(records,batch,last_value,*,gamma,lam,enabled,atol,rtol):
    assert len(records)==256
    original=np.stack([r['rewards'] for r in records]).astype(np.float64)
    corrected=np.stack([r['corrected'] for r in records])
    bonus=np.stack([r['bonus'] for r in records])
    terminated=np.stack([r['terminated'] for r in records]).astype(bool)
    truncated=np.stack([r['truncated'] for r in records]).astype(bool)
    pure=truncated&~terminated
    assert np.isfinite(corrected).all() and np.isfinite(bonus).all()
    assert np.count_nonzero(bonus[~pure])==0
    assert enabled or np.count_nonzero(bonus)==0
    np.testing.assert_array_equal(corrected,original+bonus)
    # canonical_main stores corrected rewards in a float32 rollout buffer.
    rewards=corrected.astype(np.float32).astype(np.float64)
    values=batch[5].detach().cpu().numpy().reshape(256,8)
    actual_adv=batch[3].detach().cpu().numpy().reshape(256,8)
    actual_returns=batch[4].detach().cpu().numpy().reshape(256,8)
    expected_adv,expected_returns=gae_oracle(rewards,values,last_value,terminated,truncated,gamma,lam)
    np.testing.assert_allclose(actual_adv,expected_adv,atol=atol,rtol=rtol)
    np.testing.assert_allclose(actual_returns,expected_returns,atol=atol,rtol=rtol)
    return {'status':'PASS','pure_truncations':int(pure.sum()),
        'max_advantage_abs_error':float(np.max(np.abs(actual_adv-expected_adv))),
        'max_return_abs_error':float(np.max(np.abs(actual_returns-expected_returns))),
        'atol':atol,'rtol':rtol,'oracle':'float64 GAE with float32 reward-buffer rounding and done trace mask'}
