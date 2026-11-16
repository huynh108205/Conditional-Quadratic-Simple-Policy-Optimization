"""Registered endpoints/selection/inference; independent training seed is the unit."""
import csv,json,math,random,statistics
from pathlib import Path


def load_completed_case(directory,protocol):
    directory=Path(directory);row=json.loads((directory/'result.json').read_text())
    assert row['phase'] in ['development','confirmation'] and row['status']=='COMPLETE'
    assert row['actual_steps']==protocol['realized_steps']
    episodes=[]
    with (directory/'episodes.csv').open(newline='') as f:
        for index,x in enumerate(csv.DictReader(f),1):
            assert int(x['episode_index'])==index
            step=int(x['end_step']);value=float(x['raw_return'])
            assert 0<step<=row['actual_steps'] and step%8==0 and math.isfinite(value)
            assert not episodes or step>=episodes[-1][0]
            episodes.append((step,value))
    assert len(episodes)==row['episodes'] and row['endpoint']==late_endpoint(episodes,row['actual_steps'])
    assert row['AUC_10to100']==diagnostic_auc(episodes,row['actual_steps'])
    return row


def late_endpoint(episodes,total_steps):
    assert total_steps>0
    chosen=[float(value) for step,value in episodes if 9*total_steps<=10*step<=10*total_steps]
    assert chosen and all(math.isfinite(x) for x in chosen),'Missing/nonfinite late episodes'
    return {'value':statistics.mean(chosen),'episode_count':len(chosen)}


def diagnostic_auc(episodes,total_steps):
    grouped={}
    for step,value in episodes:
        assert 0<step<=total_steps and math.isfinite(value)
        grouped.setdefault(step,[]).append(value)
    points=sorted((s,statistics.mean(v)) for s,v in grouped.items())
    start=total_steps/10
    prior=[(s,v) for s,v in points if s<=start]
    assert prior,'No observation available at AUC start; never zero-fill'
    previous=prior[-1][1];position=start;area=0.
    for step,value in points:
        if step<=start:continue
        area+=(step-position)*previous;position=step;previous=value
    area+=(total_steps-position)*previous
    return area/(total_steps-start)


def checked_rows(rows,protocol,phase,settings):
    expected={(env,label,seed) for env in protocol['environments'] for label in settings
              for seed in protocol['seeds'][phase]}
    lookup={}
    for row in rows:
        assert row['phase']==phase and row['status']=='COMPLETE'
        assert row['actual_steps']==protocol['realized_steps']
        assert row['updates']==protocol['rollouts']
        assert row['optimizer_steps']==protocol['Adam_steps_per_full_run']
        assert math.isfinite(row['endpoint']['value']) and row['endpoint']['episode_count']>0
        key=(row['env_id'],row['setting'],row['seed'])
        assert key not in lookup,'Duplicate training seed/arm'
        lookup[key]=row['endpoint']['value']
    assert set(lookup)==expected,'Incomplete/unregistered matrix: do not impute/replace'
    return lookup


def select_development(rows,protocol):
    lookup=checked_rows(rows,protocol,'development',list(protocol['settings']))
    means={};denominators={}
    for env in protocol['environments']:
        means[env]={label:statistics.mean(lookup[(env,label,seed)] for seed in protocol['seeds']['development'])
                    for label in protocol['settings']}
        denominators[env]=max(abs(means[env]['F']),1.)
    scores={label:statistics.mean((means[e][label]-means[e]['F'])/denominators[e]
              for e in protocol['environments']) for label in protocol['settings']}
    chosen_p=max(['P15','P3'],key=lambda k:round(scores[k],12))
    chosen_fixed=max(['F','E'],key=lambda k:round(scores[k],12))
    return {'selected_p':chosen_p,'selected_fixed':chosen_fixed,'scores':scores,
        'per_env_means':means,'denominators':denominators,
        'confirmation_admitted':scores[chosen_p]>0,
        'confirmation_run_count':len(protocol['environments'])*len(protocol['seeds']['confirmation'])*(2 if chosen_fixed=='F' else 3),
        'limitation':'Development selection, not confirmation or proof of population effect'}


def percentile(sorted_values,q):
    assert sorted_values and 0<=q<=1
    position=(len(sorted_values)-1)*q;low=math.floor(position);high=math.ceil(position)
    return sorted_values[low]+(position-low)*(sorted_values[high]-sorted_values[low])


def analyze_confirmation(rows,protocol,selection):
    assert selection['confirmation_admitted']
    candidate=selection['selected_p'];fixed=selection['selected_fixed']
    settings=list(dict.fromkeys(['F',candidate,fixed]))
    lookup=checked_rows(rows,protocol,'confirmation',settings)
    results={};count=protocol['analysis']['bootstrap_replicates']
    for env_index,env in enumerate(protocol['environments']):
        values={k:[lookup[(env,k,s)] for s in protocol['seeds']['confirmation']] for k in settings}
        contrasts={'primary':[x-y for x,y in zip(values[candidate],values['F'])],
                   'secondary':[x-y for x,y in zip(values[candidate],values[fixed])]}
        rng=random.Random(protocol['seeds']['analysis_bootstrap']+env_index)
        samples={k:[] for k in contrasts};n=len(protocol['seeds']['confirmation'])
        for _ in range(count):
            indices=[rng.randrange(n) for _ in range(n)]
            for k,diffs in contrasts.items():samples[k].append(statistics.mean(diffs[i] for i in indices))
        effects={}
        for kind,diffs in contrasts.items():
            qs=[.0125,.9875] if kind=='primary' else [.025,.975]
            ordered=sorted(samples[kind]);interval=[percentile(ordered,q) for q in qs]
            effects[kind]={'mean_difference':statistics.mean(diffs),'paired_differences':diffs,
                'CI':interval,'CI_level':.975 if kind=='primary' else .95,
                'interpretation':'SUPPORTED_POSITIVE_NOMINAL_CI' if interval[0]>0 else ('SUPPORTED_NEGATIVE_NOMINAL_CI' if interval[1]<0 else 'INCONCLUSIVE')}
        results[env]={'arms':{k:{'mean':statistics.mean(v),'std':statistics.stdev(v),'values':v} for k,v in values.items()},'effects':effects}
    return {'environments':results,'resampling_unit':'Paired training seed, never episode/checkpoint',
        'observed_positive_both_envs':all(x['effects']['primary']['mean_difference']>0 for x in results.values()),
        'limitation':'Six seeds per env; nominal bootstrap intervals have limited coverage; no universal superiority/equivalence claim'}
