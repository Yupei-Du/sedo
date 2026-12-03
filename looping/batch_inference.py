"""Padding-free HF generation with per-sample native RNG streams and bounded validation."""
from collections import defaultdict
import contextlib
import json
from reasoning.generators.gsm_source import stable_int_seed


def batches(cases,size):
    buckets=defaultdict(list)
    for c in cases: buckets[(len(c['input_ids']),c['budget'],c['condition'])].append(c)
    for key in sorted(buckets):
        rows=buckets[key]
        for i in range(0,len(rows),size): yield rows[i:i+size]


@contextlib.contextmanager
def sample_rng(model,cases,seed=42):
    """Use native initialize_state, preserving each singleton CUDA RNG stream."""
    import torch
    original=model.initialize_state
    streams=[]
    with torch.random.fork_rng(devices=[model.device]):
        for c in cases:
            torch.cuda.manual_seed(stable_int_seed(seed,c['source_id']))
            streams.append(torch.cuda.get_rng_state(model.device))
    def initialize(embeds,scale=1.0):
        assert len(embeds)==len(streams)
        pieces=[]
        with torch.random.fork_rng(devices=[model.device]):
            for i in range(len(streams)):
                torch.cuda.set_rng_state(streams[i],model.device)
                pieces.append(original(embeds[i:i+1],scale=scale))
                streams[i]=torch.cuda.get_rng_state(model.device)
        return torch.cat(pieces)
    model.initialize_state=initialize
    try: yield
    finally: model.initialize_state=original


def generate_batch(model,tok,cases,loops,*,native=False,seed=42,family='tiny'):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    assert len({len(c['input_ids']) for c in cases})==1
    ids=torch.tensor([c['input_ids'] for c in cases],device=model.device)
    length=ids.shape[1]
    class Stop(StoppingCriteria):
        def __init__(self):self.results=[None]*len(cases)
        def __call__(self,input_ids,scores,**kwargs):
            for i,tokens in enumerate(input_ids[:,length:].tolist()):
                if self.results[i] is not None:continue
                text=tok.decode(tokens,skip_special_tokens=True)
                reason='eos' if tokens[-1]==tok.eos_token_id else 'newline' if '\n' in text else None
                if reason:self.results[i]=(tokens,text,reason)
            return torch.tensor([x is not None for x in self.results],device=model.device)
    stop=Stop();counts=[0]
    def layer_hook(*_):counts[0]+=1
    def forward_hook(*_):
        assert counts[0]==loops,(counts[0],loops)
        counts[0]=0
    if family=='ouro':
        model.config.total_ut_steps=model.model.total_ut_steps=loops
        model.config.early_exit_threshold=model.early_exit_threshold=1.0
        model.early_exit_step=loops-1
    layer=model.transformer.core_block[0] if family=='tiny' else model.model.layers[0]
    h=layer.register_forward_hook(layer_hook)
    h2=model.register_forward_hook(forward_hook)
    if native:
        assert len(cases)==1;torch.manual_seed(stable_int_seed(seed,cases[0]['source_id']))
    try:
        with torch.inference_mode(),(contextlib.nullcontext() if native or family=='ouro' else sample_rng(model,cases,seed)):
            output=model.generate(input_ids=ids,do_sample=False,use_cache=True,**({'num_steps':loops} if family=='tiny' else {}),
                max_new_tokens=cases[0]['budget'],pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id,
                bos_token_id=tok.bos_token_id,stopping_criteria=StoppingCriteriaList([stop]))
    finally:h.remove();h2.remove()
    results=[]
    for i,c in enumerate(cases):
        item=stop.results[i]
        if item is None:
            tokens=output[i,length:].tolist();item=(tokens,tok.decode(tokens,skip_special_tokens=True),'length')
        tokens,raw,reason=item
        results.append(dict(case_id=c['case_id'],loops=loops,token_ids=tokens,raw_text=raw,text=raw.split('\n',1)[0],
            stop_reason=reason,prompt_tokens=length,output_tokens=len(tokens),state_seed=stable_int_seed(seed,c['source_id'])))
    return results
