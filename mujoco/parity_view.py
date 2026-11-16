"""Comparison-only projection for Gym0.29.1 episode elapsed time; no env access."""
import copy
import numpy as np
PARITY_SCHEMA='gym0291-exclude-episode-elapsed-v1'


def project_info_for_parity(info):
    if not isinstance(info,dict):raise TypeError('Gym info must be a dict')
    view=copy.deepcopy(info);removed=[]
    def project_episode(container,path):
        if 'episode' not in container:return
        ep=container['episode']
        if not isinstance(ep,dict) or not {'r','l','t'}.issubset(ep):
            raise ValueError('Unexpected Gym episode-statistics schema')
        if not np.isfinite(np.asarray(ep['t'])).all():raise ValueError('Nonfinite episode elapsed time')
        del ep['t'];removed.append(path+'.episode.t')
    project_episode(view,'info')
    if 'final_info' in view:
        finals=view['final_info']
        if not isinstance(finals,np.ndarray) or finals.ndim!=1 or finals.dtype!=np.dtype(object):
            raise ValueError('Expected vector final_info plain1Dobjectarray')
        for index,entry in enumerate(finals):
            if entry is None:continue
            if not isinstance(entry,dict):raise ValueError('Unexpected final_info entry')
            project_episode(entry,'info.final_info['+str(index)+']')
    return view,removed


def json_value(value):
    if isinstance(value,np.ndarray):return json_value(value.tolist())
    if isinstance(value,np.generic):return json_value(value.item())
    if isinstance(value,dict):return {k:json_value(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_value(v) for v in value]
    return value
