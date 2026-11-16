"""Run the byte-identical canonical main, adding observation and finite prefix controls.

No environment, optimizer, GAE or learning-rate loop is reimplemented here.
All output files belong to a new case directory; no resume or raw overwrite.
"""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import copy,csv,itertools,json,math,os,random,struct,sys,time,hashlib,resource
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import canonical_main as main
from canonical_trainer import Trainer as CanonicalTrainer,compute_kld
from time_limit_bootstrap import correct_time_limit_rewards
from target_oracle import verify_rollout_targets
from parity_view import project_info_for_parity,PARITY_SCHEMA,json_value
from metrics import late_endpoint,diagnostic_auc


def save_json(path,obj):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def finite_tree(obj):
    if isinstance(obj,torch.Tensor):assert bool(torch.isfinite(obj).all()),'Nonfinite model/Adam tensor'
    elif isinstance(obj,dict):
        for v in obj.values():finite_tree(v)
    elif isinstance(obj,(list,tuple)):
        for v in obj:finite_tree(v)


def bitwise_equal(a,b):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape
        assert torch.equal(a.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
                           b.detach().cpu().contiguous().reshape(-1).view(torch.uint8)),'Tensor parity failure'
    elif isinstance(a,np.ndarray):
        assert isinstance(b,np.ndarray) and a.dtype==b.dtype and a.shape==b.shape
        if a.dtype.hasobject:
            if a.dtype.fields is not None:raise TypeError('Unsupported structured object array in strict comparator')
            for x,y in zip(a.flat,b.flat):bitwise_equal(x,y)
        else:assert a.tobytes()==b.tobytes()
    elif isinstance(a,np.generic):
        assert isinstance(b,np.generic) and a.dtype==b.dtype
        if a.dtype.hasobject:raise TypeError('Unsupported structured object scalar in strict comparator')
        assert a.tobytes()==b.tobytes()
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:bitwise_equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert type(a) is type(b) and len(a)==len(b)
        for x,y in zip(a,b):bitwise_equal(x,y)
    elif isinstance(a,float):assert type(b) is float and struct.pack('!d',a)==struct.pack('!d',b),(a,b)
    else:assert type(a) is type(b) and a==b,(a,b)


def rng_state():return (torch.get_rng_state().clone(),np.random.get_state(),random.getstate())


def hash_tree(h,obj):
    """Deterministic structural hash; object arrays are traversed, never pointer-hashed."""
    h.update(type(obj).__name__.encode()+b':')
    if isinstance(obj,np.ndarray):
        h.update(str((obj.dtype.str,obj.shape)).encode())
        if obj.dtype.hasobject:
            for value in obj.flat:hash_tree(h,value)
        else:h.update(obj.tobytes())
    elif isinstance(obj,dict):
        for key in sorted(obj):hash_tree(h,key);hash_tree(h,obj[key])
    elif isinstance(obj,(list,tuple)):
        for value in obj:hash_tree(h,value)
    elif isinstance(obj,np.generic):h.update(obj.tobytes())
    else:h.update(repr(obj).encode())


class StreamRecords:
    """Append-only JSONL; bounded memory,summarycounts,optional final iterator."""
    def __init__(self,path):
        self.path=path;self.stream=path.open('x');self.count=0;self.pure_count=0
    def append(self,row):
        self.stream.write(json.dumps(json_value(row),allow_nan=False,separators=(',',':'))+'\n')
        self.count+=1;self.pure_count+=bool(row.get('pure_truncation',False))
        if self.count%256==0:self.stream.flush()
    def __len__(self):return self.count
    def __iter__(self):
        if not self.stream.closed:self.stream.flush()
        with self.path.open() as f:
            for line in f:yield json.loads(line)
    def close(self):
        if not self.stream.closed:self.stream.flush();self.stream.close()


class DiscardRecords:
    """Cross-case comparison records are unnecessary for fullreporting."""
    def append(self,row):pass


class RawWriter(SummaryWriter):
    def __init__(self,logdir,context):
        super().__init__(logdir);self.context=context;self.closed_once=False
        self.stream=(context.directory/'episodes.csv').open('x',newline='')
        self.csv=csv.writer(self.stream);self.csv.writerow(['episode_index','end_step','raw_return']);self.stream.flush()
    def add_scalar(self,tag,scalar_value,global_step=None,*pos,**kw):
        value=float(scalar_value.detach()) if isinstance(scalar_value,torch.Tensor) else float(scalar_value)
        if tag in ['losses/policy_loss','losses/value_loss','losses/entropy','charts/episodic_return']:
            assert math.isfinite(value),(tag,value)
        if tag=='charts/episodic_return':
            self.context.episodes.append((int(global_step),value))
            self.csv.writerow([len(self.context.episodes),int(global_step),value]);self.stream.flush()
        if tag=='charts/learning_rate':self.context.logged_lr.append((int(global_step),value))
        return super().add_scalar(tag,scalar_value,global_step,*pos,**kw)
    def close(self):
        if not self.closed_once:
            self.stream.flush();self.stream.close();self.closed_once=True
        return super().close()


@contextmanager
def observe_clipping():
    original=torch.nn.utils.clip_grad_norm_;norms=[]
    def spy(*pos,**kw):
        result=original(*pos,**kw);norm=float(result)
        assert math.isfinite(norm),'Nonfinite preclip norm'
        norms.append(norm);return result
    torch.nn.utils.clip_grad_norm_=spy
    try:yield norms
    finally:torch.nn.utils.clip_grad_norm_=original


class MonitoredTrainer(CanonicalTrainer):
    def __init__(self,args,agent,optimizer,writer,context):
        setting=context.protocol['settings'][context.label]
        assert setting['actor_loss']=='canonical' and setting['actor_epsilon']==setting['critic_epsilon']==args.epsilon
        super().__init__(args,agent,optimizer,writer)
        self.context=context;context.trainer=self
        original_step=optimizer.step
        def counted_step(*pos,**kw):
            answer=original_step(*pos,**kw);context.optimizer_steps+=1;return answer
        optimizer.step=counted_step
    def compute_policy_loss(self,ratios,mb_advantages):
        return CanonicalTrainer.compute_policy_loss(self,ratios,mb_advantages)
    def train(self,step,*batch):
        c=self.context;c.updates+=1
        assert step==c.updates*c.protocol['batch_size']
        assert step==c.actual_steps
        old_rng=rng_state() if c.capture else None
        captured=tuple(x.detach().cpu().clone() for x in batch) if c.capture else None
        lr=self.optimizer.param_groups[0]['lr']
        assert lr==self.args.learning_rate*(1-(c.updates-1)/c.protocol['rollouts'])
        before=c.optimizer_steps
        check_rng=rng_state()
        with torch.no_grad():
            last_value=self.agent.get_value(torch.as_tensor(c.last_next_obs,dtype=torch.float32)).cpu().numpy().reshape(-1)
        bitwise_equal(check_rng,rng_state())
        c.target_checks.append(verify_rollout_targets(c.transitions,batch,last_value,
            gamma=self.args.gamma,lam=self.args.gae_lambda,
            enabled=c.protocol['settings'][c.label]['time_limit_correction'],
            atol=c.protocol['technical_gate']['target_atol'],rtol=c.protocol['technical_gate']['target_rtol']))
        c.transitions.clear()
        before=c.optimizer_steps
        if c.reference:
            CanonicalTrainer.train(self,step,*batch)
            norms=None
        else:
            with observe_clipping() as norms:super().train(step,*batch)
            assert len(norms)==40
        assert c.optimizer_steps-before==40
        finite_tree(self.agent.state_dict());finite_tree(self.optimizer.state_dict())
        if c.capture:
            c.snapshots.append(copy.deepcopy({'batch':captured,'pre_rng':old_rng,'post_rng':rng_state(),
                'model':self.agent.state_dict(),'Adam':self.optimizer.state_dict(),'lr':lr,'step':step}))
        if not c.reference:
            rng_before=rng_state() if c.capture else None
            with torch.no_grad():
                obs,actions,old_logp,_,_,_,old_mean,old_std=batch
                _,new_logp,_,_,dist=self.agent.get_action_and_value(obs,actions)
                dev=(torch.exp(new_logp-old_logp)-1).abs()
                kl=compute_kld(old_mean,old_std,dist.loc,dist.scale).sum(-1).mean()
                assert bool(torch.isfinite(dev).all()) and bool(torch.isfinite(kl))
                row={'update':c.updates,'step':step,'learning_rate':lr,
                    'final_old_to_new_latent_KL':float(kl),'final_abs_ratio_mean':float(dev.mean()),
                    'final_abs_ratio_p99':float(torch.quantile(dev,.99)),'final_abs_ratio_max':float(dev.max()),
                    'preclip_norm_mean':float(np.mean(norms)),'preclip_norm_max':max(norms),
                    'fraction_steps_clipped':sum(x>self.args.max_grad_norm for x in norms)/40}
            assert all(math.isfinite(v) for v in row.values())
            if c.capture:bitwise_equal(rng_before,rng_state())
            c.diag.writerow(row);c.diag_stream.flush()
        now=time.perf_counter()
        c.rollout_seconds.append(now-c.last_rollout_time);c.last_rollout_time=now
        c.actual_steps=step
        save_json(c.directory/'progress.json',{'status':'RUNNING','updates':c.updates,
            'actual_steps':step,'optimizer_steps':c.optimizer_steps,'episodes':len(c.episodes)})


def run_case(directory,protocol,*,env_id,label,seed,phase,prefix_rollouts=None,reference=False,capture=False):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=False)
    assert env_id in protocol['environments'] and label in protocol['settings']
    assert phase in ['validation','reporting']
    if phase=='validation':assert prefix_rollouts==4 and seed in protocol['technical_gate']['seeds']
    else:
        assert prefix_rollouts is None and seed in protocol['seeds']['reporting']
        assert not reference and not capture, 'Reporting never retains model/batch snapshots'
    assert not reference or (label=='F' and phase=='validation')
    context=SimpleNamespace(directory=directory,protocol=protocol,label=label,reference=reference,
        capture=capture,episodes=[],logged_lr=[],snapshots=[],optimizer_steps=0,updates=0,actual_steps=0,
        env_step_calls_attempted=0,env_step_calls_completed=0,trainer=None,writer=None,envs=None,
        transitions=[],target_checks=[],boundary_rows=[],value_forward_calls=0,value_states=0,
        trajectory_hasher=hashlib.sha256(),raw_trajectory_hasher=hashlib.sha256(),
        episode_info=[],raw_episode_info=[],clock_exclusions=0,rollout_seconds=[],last_rollout_time=None)
    if phase=='reporting':
        context.boundary_rows=StreamRecords(directory/'boundaries.jsonl')
        context.raw_episode_info=StreamRecords(directory/'episode_info_raw.jsonl')
        context.episode_info=DiscardRecords()
    fields=['update','step','learning_rate','final_old_to_new_latent_KL','final_abs_ratio_mean',
        'final_abs_ratio_p99','final_abs_ratio_max','preclip_norm_mean','preclip_norm_max','fraction_steps_clipped']
    context.diag_stream=(directory/'rollout_diagnostics.csv').open('x',newline='')
    context.diag=csv.DictWriter(context.diag_stream,fieldnames=fields);context.diag.writeheader();context.diag_stream.flush()
    old_cwd=Path.cwd();old_argv=sys.argv[:]
    originals={k:getattr(main,k) for k in ['Trainer','SummaryWriter','tqdm','Agent','get_args']}
    def get_args():
        args=originals['get_args']()
        assert args.policy_layers==3 and args.total_time_steps==10000000
        assert args.num_envs==8 and args.num_steps==256 and args.batch_size==2048
        assert args.mini_batches==4 and args.update_epochs==10 and args.minibatch_size==512
        assert args.epsilon==.2 and args.learning_rate==3e-4 and args.learning_rate_decay
        return args
    def agent(envs,layers):
        context.envs=envs
        context.shapes={'observation':list(envs.single_observation_space.shape),'action':list(envs.single_action_space.shape)}
        assert len(context.shapes['observation'])==len(context.shapes['action'])==1
        assert all(d>0 for dims in context.shapes.values() for d in dims)
        original_step=envs.step
        def counted_env_step(actions):
            context.env_step_calls_attempted+=1
            assert context.env_step_calls_attempted<=(prefix_rollouts or protocol['rollouts'])*256
            answer=original_step(actions)
            context.env_step_calls_completed+=1
            context.actual_steps=8*context.env_step_calls_completed
            next_obs,rewards,terminated,truncated,info=answer
            # Snapshot the complete original transition before adding a training-only bonus.
            before_answer=copy.deepcopy(answer)
            def final_values(observations):
                context.value_forward_calls+=1;context.value_states+=len(observations)
                before_rng=rng_state()
                with torch.no_grad():
                    values=context.trainer.agent.get_value(torch.as_tensor(observations,dtype=torch.float32)).cpu().numpy()
                bitwise_equal(before_rng,rng_state())
                return values
            enabled=protocol['settings'][label]['time_limit_correction']
            corrected,metadata=correct_time_limit_rewards(rewards,terminated,truncated,info,
                final_values,gamma=protocol['gamma'],enabled=enabled)
            bitwise_equal(before_answer,answer)
            if not enabled:assert corrected is rewards
            pure=np.asarray(truncated)&~np.asarray(terminated)
            context.transitions.append({'rewards':np.asarray(rewards).copy(),
                'corrected':np.asarray(corrected).copy(),'terminated':np.asarray(terminated).copy(),
                'truncated':np.asarray(truncated).copy(),'bonus':metadata['bonus'].copy()})
            # Include raw episode info (return and length), flags, actions, normalized
            # observations/rewards. Equality across cases catches wrapper-stat drift.
            # Only cross-case comparison excludes documented wall-clock metadata.
            # Same-step full-info immutability above remains strict, including t.
            view,clock_paths=project_info_for_parity(info)
            context.clock_exclusions+=len(clock_paths)
            hash_tree(context.raw_trajectory_hasher,(np.asarray(actions),answer))
            hash_tree(context.trajectory_hasher,(np.asarray(actions),(next_obs,rewards,terminated,truncated,view)))
            if 'final_info' in info or 'episode' in info:
                context.episode_info.append(copy.deepcopy({'final_info':view.get('final_info'),'episode':view.get('episode')}))
                context.raw_episode_info.append({'end_step':context.actual_steps,'clock_exclusion_paths':clock_paths,
                    'final_info':copy.deepcopy(info.get('final_info')),'episode':copy.deepcopy(info.get('episode'))})
            for index in np.flatnonzero(np.asarray(terminated)|np.asarray(truncated)):
                context.boundary_rows.append({'end_step':context.actual_steps,'vector_index':int(index),
                    'terminated':bool(terminated[index]),'truncated':bool(truncated[index]),
                    'pure_truncation':bool(pure[index]),'original_reward':float(rewards[index]),
                    'corrected_reward':float(corrected[index]),'bonus':float(metadata['bonus'][index]),
                    'final_observation_valid':bool(info.get('_final_observation',np.zeros(8,dtype=bool))[index])})
            context.last_next_obs=np.asarray(next_obs).copy()
            return next_obs,corrected,terminated,truncated,info
        envs.step=counted_env_step
        return originals['Agent'](envs,layers)
    def writer(logdir):
        context.writer=RawWriter(logdir,context);return context.writer
    main.get_args=get_args;main.Agent=agent;main.SummaryWriter=writer
    main.Trainer=lambda args,agent,optimizer,writer:MonitoredTrainer(args,agent,optimizer,writer,context)
    if prefix_rollouts is not None:main.tqdm=lambda iterable:itertools.islice(iterable,prefix_rollouts)
    started=time.perf_counter()
    try:
        os.chdir(directory);sys.argv=['canonical_main.py','--policy_layers','3']
        context.last_rollout_time=time.perf_counter()
        main.main(env_id,seed,'spo')
        expected=prefix_rollouts or protocol['rollouts']
        assert context.updates==expected and context.actual_steps==expected*2048 and context.optimizer_steps==expected*40
        assert context.episodes,'No raw episode logged; cannot validate endpoint pipeline'
        t=context.trainer
        checkpoint={'model':t.agent.state_dict(),'optimizer':t.optimizer.state_dict(),'args':vars(t.args),
            'actor_setting':protocol['settings'][label],'rng':rng_state(),'actual_steps':context.actual_steps,
            'limitation':'Not a complete environment-resumable checkpoint; no automatic resume'}
        torch.save(checkpoint,directory/'checkpoint_final.pt')
        result={'status':'COMPLETE','phase':phase,'env_id':env_id,'setting':label,'seed':seed,
            'reference_native_actor':reference,'actual_steps':context.actual_steps,'updates':context.updates,
            'optimizer_steps':context.optimizer_steps,'episodes':len(context.episodes),
            'wall_seconds':time.perf_counter()-started,'intended_full_steps':10000000,
            'realized_full_steps':9998336,'LR_schedule_rollouts':4882,'args':vars(t.args),
            'endpoint':None if phase=='validation' else late_endpoint(context.episodes,context.actual_steps),
            'AUC_10to100':None if phase=='validation' else diagnostic_auc(context.episodes,context.actual_steps),
            'validation_is_not_utility_selection':phase=='validation',
            'shapes':context.shapes,'target_checks':context.target_checks,
            'trajectory_sha256':context.trajectory_hasher.hexdigest(),
            'raw_trajectory_sha256':context.raw_trajectory_hasher.hexdigest(),
            'parity_schema':PARITY_SCHEMA,'clock_exclusions':context.clock_exclusions,
            'boundary_count':len(context.boundary_rows),
            'pure_truncation_count':sum(r['pure_truncation'] for r in context.boundary_rows),
            'value_forward_calls':context.value_forward_calls,'value_states':context.value_states,
            'rollout_seconds':context.rollout_seconds,'process_peak_RSS_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        if phase=='reporting':
            context.raw_episode_info.close();context.boundary_rows.close()
            save_json(directory/'stream_summary.json',{
                'raw_episode_info_rows':len(context.raw_episode_info),'boundary_rows':len(context.boundary_rows),
                'pure_truncation_rows':context.boundary_rows.pure_count,'format':'append-onlyJSONL'})
        else:
            save_json(directory/'episode_info_raw.json',json_value(context.raw_episode_info))
            save_json(directory/'boundaries.json',context.boundary_rows)
        save_json(directory/'result.json',result)
        return result,context
    except BaseException as exc:
        save_json(directory/'failure.json',{'status':'FAIL_STOP','error':repr(exc),'phase':phase,
            'actual_completed_steps':context.actual_steps,'attempted_step_calls':context.env_step_calls_attempted,
            'completed_step_calls':context.env_step_calls_completed,'updates_started':context.updates,
            'optimizer_steps':context.optimizer_steps})
        raise
    finally:
        if phase=='reporting':
            context.raw_episode_info.close();context.boundary_rows.close()
        if context.envs is not None:context.envs.close()
        if context.writer is not None:context.writer.close()
        context.diag_stream.flush();context.diag_stream.close()
        for name,value in originals.items():setattr(main,name,value)
        os.chdir(old_cwd);sys.argv=old_argv
