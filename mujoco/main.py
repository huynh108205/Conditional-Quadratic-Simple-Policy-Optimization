"""Train the paper's three-layer CQ-SPO-BC policy on a MuJoCo-v4 task."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import time

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from agent import Agent
from trainer import Trainer


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-id', default='Ant-v4', choices=[
        'Ant-v4', 'HalfCheetah-v4', 'Hopper-v4', 'Humanoid-v4',
        'HumanoidStandup-v4', 'Walker2d-v4'])
    parser.add_argument('--seed', type=int, default=1010270201)
    parser.add_argument('--total-timesteps', type=int, default=10_000_000)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--torch-threads', type=int, default=2)
    parser.add_argument('--output-dir', type=Path)
    # Paper defaults; architecture, BC backbone and conditional actor stay fixed.
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--num-envs', type=int, default=8)
    parser.add_argument('--num-steps', type=int, default=256)
    parser.add_argument('--mini-batches', type=int, default=4)
    parser.add_argument('--update-epochs', type=int, default=10)
    args = parser.parse_args()
    positive = [args.total_timesteps, args.torch_threads, args.num_envs,
                args.num_steps, args.mini_batches, args.update_epochs]
    if min(positive) <= 0 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Step counts, thread counts and learning rate must be positive')
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.mini_batches:
        parser.error('Batch size must be divisible by --mini-batches')
    args.minibatch_size = args.batch_size // args.mini_batches
    if args.minibatch_size < 2 or args.total_timesteps < args.batch_size:
        parser.error('Need at least one rollout and at least two samples per minibatch')
    args.gamma, args.gae_lambda, args.epsilon = 0.99, 0.95, 0.2
    args.c_1, args.c_2, args.max_grad_norm = 0.5, 0.0, 0.5
    args.advantage_normalization = True
    return args


def make_env(env_id, gamma):
    def thunk():
        env = gym.make(env_id)
        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(env, lambda o: np.clip(o, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        return gym.wrappers.TransformReward(env, lambda r: float(np.clip(r, -10, 10)))
    return thunk


def bootstrap_rewards(rewards, terminated, truncated, info, value_fn, gamma):
    """Add gamma*V(final_obs) after reward wrappers for pure time limits only."""
    rewards = np.asarray(rewards)
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    if rewards.ndim != 1 or rewards.shape != terminated.shape or rewards.shape != truncated.shape:
        raise ValueError('Expected one reward and terminal flag per environment')
    if not np.isfinite(rewards).all():
        raise FloatingPointError('Nonfinite environment reward')
    selected = truncated & ~terminated
    if not selected.any():
        return rewards
    valid = np.asarray(info.get('_final_observation', []), dtype=bool)
    finals = info.get('final_observation', [])
    if valid.shape != selected.shape or not valid[selected].all() or len(finals) != len(rewards):
        raise ValueError('Missing final observation for time-limit bootstrap')
    indices = np.flatnonzero(selected)
    if any(finals[index] is None for index in indices):
        raise ValueError('Missing final observation for time-limit bootstrap')
    observations = np.stack([np.asarray(finals[index], dtype=np.float32) for index in indices])
    if observations.ndim < 2 or not np.isfinite(observations).all():
        raise ValueError('Invalid final observation')
    values = np.asarray(value_fn(observations), dtype=np.float64)
    if values.shape not in [(len(indices),), (len(indices), 1)] or not np.isfinite(values).all():
        raise ValueError('Invalid final-state value')
    corrected = rewards.astype(np.float64, copy=True)
    corrected[indices] += gamma * values.reshape(-1)
    if not np.isfinite(corrected).all():
        raise FloatingPointError('Nonfinite bootstrapped reward')
    return corrected


def compute_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda):
    advantages = torch.zeros_like(rewards)
    last_gae = 0
    for t in reversed(range(len(rewards))):
        non_terminal = 1.0 - next_done if t == len(rewards) - 1 else 1.0 - dones[t + 1]
        following = next_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * following * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def run(args):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu')
    torch.set_num_threads(args.torch_threads)
    if torch.get_num_interop_threads() != args.torch_threads:
        torch.set_num_interop_threads(args.torch_threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        args.output_dir = Path('runs') / f'{args.env_id}_cq-spo-bc_{args.seed}_{stamp}'
    args.output_dir.mkdir(parents=True, exist_ok=False)
    configuration = {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()}
    configuration.update(algorithm='CQ-SPO-BC', policy_layers=3,
                         time_limit_bootstrap=True, critic_loss='half-MSE')
    (args.output_dir / 'config.json').write_text(json.dumps(configuration, indent=2) + '\n')
    envs = None
    writer = None
    started = time.time()
    try:
        envs = gym.vector.AsyncVectorEnv([make_env(args.env_id, args.gamma)
                                         for _ in range(args.num_envs)])
        if not isinstance(envs.single_action_space, gym.spaces.Box):
            raise ValueError('A continuous Box action space is required')
        agent = Agent(envs).to(device)
        optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate)
        writer = SummaryWriter(str(args.output_dir))
        writer.add_text('configuration', json.dumps(configuration, indent=2))
        trainer = Trainer(args, agent, optimizer, writer)
        shape = (args.num_steps, args.num_envs)
        observations = torch.zeros(shape + envs.single_observation_space.shape, device=device)
        actions = torch.zeros(shape + envs.single_action_space.shape, device=device)
        rewards = torch.zeros(shape, device=device)
        dones = torch.zeros(shape, device=device)
        values = torch.zeros(shape, device=device)
        old_mean = torch.zeros_like(actions)
        old_std = torch.zeros_like(actions)
        next_obs, _ = envs.reset(seed=args.seed)
        next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        next_done = torch.zeros(args.num_envs, device=device)
        global_step = 0
        updates = args.total_timesteps // args.batch_size
        episode_returns = []
        with (args.output_dir / 'episodes.csv').open('x', newline='') as stream:
            episode_writer = csv.writer(stream)
            episode_writer.writerow(['episode_index', 'end_step', 'raw_return'])
            for update in tqdm(range(1, updates + 1), desc=args.env_id):
                optimizer.param_groups[0]['lr'] = args.learning_rate * (1 - (update - 1) / updates)
                for step in range(args.num_steps):
                    global_step += args.num_envs
                    observations[step], dones[step] = next_obs, next_done
                    with torch.no_grad():
                        action, _, _, value, distribution = agent.get_action_and_value(next_obs)
                    actions[step], values[step] = action, value.flatten()
                    old_mean[step], old_std[step] = distribution.loc, distribution.scale
                    next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())

                    def final_values(finals):
                        with torch.no_grad():
                            return agent.get_value(torch.as_tensor(
                                finals, dtype=torch.float32, device=device)).cpu().numpy()

                    corrected = bootstrap_rewards(reward, terminated, truncated, info,
                                                  final_values, args.gamma)
                    rewards[step] = torch.as_tensor(corrected, dtype=torch.float32, device=device)
                    next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
                    next_done = torch.as_tensor(np.logical_or(terminated, truncated),
                                                dtype=torch.float32, device=device)
                    for item in info.get('final_info', []):
                        if item is not None:
                            raw_return = float(item['episode']['r'][0])
                            episode_returns.append((global_step, raw_return))
                            episode_writer.writerow([len(episode_returns), global_step, raw_return])
                            writer.add_scalar('charts/episodic_return', raw_return, global_step)
                stream.flush()
                with torch.no_grad():
                    next_value = agent.get_value(next_obs).reshape(1, -1)
                    advantages, returns = compute_gae(rewards, values, dones, next_value,
                                                     next_done, args.gamma, args.gae_lambda)
                trainer.train(
                    global_step, observations.reshape((-1,) + envs.single_observation_space.shape),
                    actions.reshape((-1,) + envs.single_action_space.shape),
                    advantages.reshape(-1), returns.reshape(-1),
                    old_mean.reshape(args.batch_size, -1), old_std.reshape(args.batch_size, -1),
                    envs.single_action_space.low, envs.single_action_space.high)
                writer.add_scalar('charts/learning_rate', optimizer.param_groups[0]['lr'], global_step)
                writer.add_scalar('charts/SPS', int(global_step / (time.time() - started)), global_step)
        torch.save({'agent': agent.state_dict(), 'optimizer': optimizer.state_dict(),
                    'args': configuration, 'global_step': global_step},
                   args.output_dir / 'checkpoint.pt')
        late = [value for step, value in episode_returns
                if 9 * global_step <= 10 * step <= 10 * global_step]
        result = dict(algorithm='CQ-SPO-BC', env_id=args.env_id, seed=args.seed,
                      status='COMPLETE' if global_step == updates * args.batch_size else 'INCOMPLETE',
                      actual_steps=global_step, optimizer_steps=trainer.optimizer_steps,
                      episodes=len(episode_returns), endpoint=statistics.mean(late) if late else None,
                      late_episodes=len(late), wall_seconds=time.time() - started)
        (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
        print(f'Outputs: {args.output_dir.resolve()}')
        return result
    finally:
        if envs is not None:
            envs.close()
        if writer is not None:
            writer.close()


if __name__ == '__main__':
    run(get_args())
