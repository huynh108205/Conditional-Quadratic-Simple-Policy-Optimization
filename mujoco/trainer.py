"""CQ-SPO-BC: conditional quadratic actor objective and critic half-MSE."""
import numpy as np
import torch
from torch import nn

from moments import objective, prepare_reference


class Trainer:
    def __init__(self, args, agent, optimizer, writer=None):
        self.args = args
        self.agent = agent
        self.optimizer = optimizer
        self.writer = writer
        self.optimizer_steps = 0

    def train(self, step, observations, actions, advantages, returns, old_mean, old_std,
              lower, upper):
        reference = prepare_reference(old_mean.detach(), old_std.detach(),
                                      actions.detach(), lower, upper)
        indices = np.arange(self.args.batch_size)
        for _ in range(self.args.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, self.args.batch_size, self.args.minibatch_size):
                mb = indices[start:start + self.args.minibatch_size]
                _, _, entropy, value, distribution = self.agent.get_action_and_value(
                    observations[mb], actions[mb])
                current_advantages = advantages[mb]
                if self.args.advantage_normalization:
                    current_advantages = (current_advantages - current_advantages.mean()) / (
                        current_advantages.std() + 1e-8)
                policy_loss = -objective(
                    distribution.loc, distribution.scale, reference.subset(mb),
                    current_advantages, self.args.epsilon).mean()
                value_loss = 0.5 * ((value.view(-1) - returns[mb]) ** 2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + value_loss * self.args.c_1 - entropy_loss * self.args.c_2
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite CQ-SPO-BC objective')
                self.optimizer.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.agent.parameters(), self.args.max_grad_norm)
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError('Nonfinite CQ-SPO-BC gradient')
                self.optimizer.step()
                self.optimizer_steps += 1
                if self.writer is not None:
                    self.writer.add_scalar('losses/policy_loss', policy_loss.item(), step)
                    self.writer.add_scalar('losses/value_loss', value_loss.item(), step)
                    self.writer.add_scalar('losses/entropy', entropy_loss.item(), step)
