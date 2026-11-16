"""Iter12 gate-only bridge: select canonical critic branch with a real bool.

Legacy loop, GAE, rewards, optimizer and actor loss are imported unchanged.
Instrumentation observes gradients/parameters without altering them or RNG.
"""
from contextlib import contextmanager
from pathlib import Path
import copy,csv,math
import torch
import legacy_runtime as legacy
from legacy_runtime import bitwise_equal,save_json,rng_state


def block_norm(parameters):
    squares=[p.grad.detach().double().square().sum() for p in parameters if p.grad is not None]
    return float(torch.sqrt(torch.stack(squares).sum())) if squares else 0.0


class MSEMonitoredTrainer(legacy.MonitoredTrainer):
    def __init__(self,args,agent,optimizer,writer,context):
        setting=context.protocol['settings'][context.label]
        selected=setting['clip_value_loss']
        assert type(selected) is bool and args.clip_value_loss is True
        assert selected==(setting['critic_loss']=='clipped')
        args.clip_value_loss=selected
        super().__init__(args,agent,optimizer,writer,context)
        self.actor_parameters=list(agent.actor_mean.parameters())+[agent.actor_log_std]
        self.critic_parameters=list(agent.critic.parameters())
        assert not ({id(p) for p in self.actor_parameters}&{id(p) for p in self.critic_parameters})
        context.first_Adam_snapshot=None
        self.value_rows=[];self.gradient_rows=[];self.displacements=[]
        self.diagnostic_path=context.directory/'critic_optimizer_diagnostics.csv'
        self.fields=['update','step','clip_value_loss','common_MSE','would_be_clipped_plateau_fraction',
            'actor_preclip_norm','weighted_critic_preclip_norm','actor_Adam_displacement_mean',
            'actor_Adam_displacement_max','Adam_steps']
        with self.diagnostic_path.open('x',newline='') as stream:
            csv.DictWriter(stream,fieldnames=self.fields).writeheader()
        original_step=optimizer.step
        def observed_step(*pos,**kw):
            before=[p.detach().clone() for p in self.actor_parameters]
            answer=original_step(*pos,**kw)
            distance=math.sqrt(sum(float((p.detach().double()-old.double()).square().sum())
                                   for p,old in zip(self.actor_parameters,before)))
            assert math.isfinite(distance);self.displacements.append(distance)
            if context.optimizer_steps==1 and context.capture:
                context.first_Adam_snapshot=copy.deepcopy((agent.state_dict(),optimizer.state_dict(),rng_state()))
            return answer
        optimizer.step=observed_step

    def compute_value_loss(self,new_value,mb_returns,mb_values):
        # No alternate training loss: the canonical branch is authoritative.
        loss=super().compute_value_loss(new_value,mb_returns,mb_values)
        with torch.no_grad():
            value=new_value.view(-1);delta=value-mb_values
            raw=(value-mb_returns).square()
            clipped=mb_values+delta.clamp(-self.args.epsilon,self.args.epsilon)
            plateau=((clipped-mb_returns).square()>raw)&(delta.abs()>self.args.epsilon)
            row=(float(.5*raw.mean()),float(plateau.float().mean()))
            assert all(math.isfinite(v) for v in row);self.value_rows.append(row)
        return loss

    def train(self,step,*batch):
        self.value_rows=[];self.gradient_rows=[];self.displacements=[]
        original=torch.nn.utils.clip_grad_norm_
        def observe(parameters,*pos,**kw):
            parameters=list(parameters)
            self.gradient_rows.append((block_norm(self.actor_parameters),block_norm(self.critic_parameters)))
            return original(parameters,*pos,**kw)
        torch.nn.utils.clip_grad_norm_=observe
        try:super().train(step,*batch)
        finally:torch.nn.utils.clip_grad_norm_=original
        assert len(self.value_rows)==len(self.gradient_rows)==len(self.displacements)==40
        row={'update':self.context.updates,'step':step,'clip_value_loss':int(self.args.clip_value_loss),
             'common_MSE':sum(r[0] for r in self.value_rows)/40,
             'would_be_clipped_plateau_fraction':sum(r[1] for r in self.value_rows)/40,
             'actor_preclip_norm':sum(r[0] for r in self.gradient_rows)/40,
             'weighted_critic_preclip_norm':sum(r[1] for r in self.gradient_rows)/40,
             'actor_Adam_displacement_mean':sum(self.displacements)/40,
             'actor_Adam_displacement_max':max(self.displacements),'Adam_steps':40}
        assert all(math.isfinite(v) for v in row.values())
        before=rng_state()
        with self.diagnostic_path.open('a',newline='') as stream:
            csv.DictWriter(stream,fieldnames=self.fields).writerow(row)
        bitwise_equal(before,rng_state())


@contextmanager
def selected_trainer():
    original=legacy.MonitoredTrainer
    legacy.MonitoredTrainer=MSEMonitoredTrainer
    try:yield
    finally:legacy.MonitoredTrainer=original


def run_case(*pos,reference=False,**kw):
    if reference:
        return legacy.run_case(*pos,reference=True,**kw)
    with selected_trainer():
        result,context=legacy.run_case(*pos,reference=False,**kw)
    selected=context.protocol['settings'][context.label]['clip_value_loss']
    assert type(result['args']['clip_value_loss']) is bool and result['args']['clip_value_loss'] is selected
    return result,context
