"""Canonical SPO/BC training loop with N2 actor estimator; OFF delegates."""
import numpy as np
import torch
import torch.nn as nn
from canonical_trainer import Trainer, compute_kld
from n2_moments import prepare_reference, objective, domain_diagnostics


class N2Trainer(Trainer):
    def __init__(self, args, agent, optimizer, writer, lower, upper, enabled=True):
        super().__init__(args, agent, optimizer, writer)
        self.lower, self.upper, self.enabled = lower, upper, enabled
        self.optimizer_steps = 0
        self.diagnostics = []
        if enabled and (args.algo != 'spo' or args.c_2 != 0 or args.adaptive_learning_rate):
            raise ValueError('Scope is SPO,c2=0,no adaptive LR')

    def train(self, global_step, b_obs, b_actions, b_log_probs, b_advantages, b_returns, b_values, b_mean, b_std):
        if not self.enabled:
            return super().train(global_step, b_obs, b_actions, b_log_probs, b_advantages,
                                 b_returns, b_values, b_mean, b_std)
        with torch.no_grad():
            recomputed = torch.distributions.Normal(b_mean, b_std).log_prob(b_actions).sum(-1)
            torch.testing.assert_close(recomputed, b_log_probs, rtol=1e-5, atol=1e-6)
            reference = prepare_reference(b_mean.detach(), b_std.detach(), b_actions.detach(),
                                          self.lower, self.upper)
        indices = np.arange(self.args.batch_size)
        for epoch in range(self.args.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, self.args.batch_size, self.args.minibatch_size):
                mb = indices[start:start+self.args.minibatch_size]
                _, new_logp, entropy, value, distribution = self.agent.get_action_and_value(b_obs[mb], b_actions[mb])
                mu = distribution.loc.reshape(self.args.minibatch_size, -1)
                std = distribution.scale.reshape(self.args.minibatch_size, -1)
                kl = compute_kld(b_mean[mb], b_std[mb], mu, std).sum(-1)
                self.writer.add_scalar('This is for plotting/kl_divergence', kl.mean(), global_step)
                advantages = b_advantages[mb]
                if self.args.advantage_normalization:
                    advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
                current = reference.subset(mb)
                policy_loss = -objective(mu, std, current, advantages, self.args.epsilon).mean()
                value_loss = self.compute_value_loss(value, b_returns[mb], b_values[mb])
                entropy_loss = entropy.mean()
                loss = policy_loss + value_loss*self.args.c_1-entropy_loss*self.args.c_2
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite objective; stop before backward/Adam')
                # Diagnostic ratio remains latent; no executed-ratio label.
                ratio = (new_logp-b_log_probs[mb]).exp()
                self.writer.add_scalar('charts/ratio_deviation', (ratio-1).abs().mean(), global_step)
                self.writer.add_scalar('losses/policy_loss', policy_loss.item(), global_step)
                self.writer.add_scalar('losses/value_loss', value_loss.item(), global_step)
                self.writer.add_scalar('losses/entropy', entropy_loss.item(), global_step)
                self.optimizer.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.agent.parameters(), self.args.max_grad_norm)
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError('Nonfinite gradient; stop before Adam')
                self.optimizer.step()
                self.optimizer_steps += 1
                self.diagnostics.append(domain_diagnostics(std, current))
