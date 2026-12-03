"""Prepare the paired chain and original GSM-Infinite study."""
import argparse
from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import random
from looping.data_io import read_jsonl, write_json, write_jsonl
from looping.scoring import evaluate, rescore, integer_metrics
from reasoning.generators.gsm_source import TEMPLATES, generate_upstream_record, verify_canonical_record, render_event, render_prompt, expression_references

WORDS = [
    'eagles owls foxes bears wolves deer lions tigers pandas ducks geese swans cranes hawks crows doves robins'.split(),
    'art music law medical business nursing dance drama language cooking sports design science math trade acting film'.split(),
    'comedy drama action fantasy horror mystery musical romance thriller western crime sports history war nature travel science'.split(),
]

def binary_operations(expr):
    if expr["op"] in ("ref", "literal"):
        return 0
    return len(expr["args"]) - 1 + sum(binary_operations(a) for a in expr["args"])


def targets(record):
    previous, eligible = set(), []
    for i,e in enumerate(record['events']):
        if binary_operations(e['expression']) == 1 and expression_references(e['expression']) & previous:
            eligible.append(i)
        previous.add(e['node_id'])
    return sorted(set(eligible[:1]+eligible[-1:]))


def prompt_and_answer(record, index, condition, *, include_instruction=True):
    event = record['events'][index]
    line = render_event(record, event)
    rhs = line[len(event['name'])+3:].rsplit(' = ', 1)[0]
    if condition == 'numeric':
        nodes = {n['node_id']:n for n in record['nodes']}
        for node_id in sorted(expression_references(event['expression']), key=lambda x:len(nodes[x]['name']), reverse=True):
            rhs = rhs.replace(nodes[node_id]['name'], str(nodes[node_id]['value']))
        return f'Calculation:\n{rhs} = ', str(event['value'])
    prefix = render_prompt(record).replace(
        'Give a concise solution. End with [ANSWER] followed by the integer.',
        'Continue the unfinished calculation. Write only its completion on one line.')
    if not include_instruction:
        prefix = prefix.split('\n',1)[1].lstrip('\n')
    prefix += ''.join(render_event(record,e)+'\n' for e in record['events'][:index])
    if condition == 'value':
        return prefix+f"{event['name']} = {rhs} = ", str(event['value'])
    return prefix+f"{event['name']} = ", rhs+f" = {event['value']}"


def chain(depth, template, index, split):
    """A fixed target arithmetic tuple is shared across depths within a group."""
    ti=TEMPLATES.index(template)
    offset=10000000 if split=='dev' else 20000000 if split=='test' else 30000000
    group=offset+ti*100000+index
    rng=random.Random(group)
    op=['add','sub','mul'][index%3]
    c=rng.randint(2,3) if op=='mul' else rng.randint(1,9)
    left=rng.randint(c,30) if op=='sub' else rng.randint(1,30)
    value=left+c if op=='add' else left-c if op=='sub' else left*c
    backward=[(left,op,c,value)]
    rng=random.Random(group+depth*100000000)
    current=left
    for _ in range(depth-1):
        choices=[]
        for po in ('add','sub','mul'):
            for pc in (range(2,4) if po=='mul' else range(1,10)):
                prev=current-pc if po=='add' else current+pc if po=='sub' else current//pc
                if po=='mul' and (current%pc or current==0): continue
                if not 0<=prev<=99: continue
                next_op,next_c=backward[-1][1:3]
                if {po,next_op}=={'add','sub'} and pc==next_c: continue
                choices.append((prev,po,pc,current))
        edge=rng.choice(choices);backward.append(edge);current=edge[0]
    edges=list(reversed(backward))
    if split=="demo":
        assert depth==3
        edges=[(8,"add",3,11),(11,"mul",2,22),(22,"sub",5,17)]
        value=17
    words=WORDS[ti].copy();rng.shuffle(words)
    names=[f'adult {w}' if ti==0 else f'{w} schools' if ti==1 else f'{w} awards' for w in words[:depth+1]]
    nodes=[dict(node_id='x0',name=names[0],value=edges[0][0],expression=dict(op='literal',value=edges[0][0]))]
    statements=[f'The number of {names[0]} is {edges[0][0]}.']
    for i,(a,o,k,b) in enumerate(edges,1):
        expr=dict(op=o,args=[dict(op='ref',node_id=f'x{i-1}'),dict(op='literal',value=k)])
        nodes.append(dict(node_id=f'x{i}',name=names[i],value=b,expression=expr))
        rel=f'{k} more than' if o=='add' else f'{k} fewer than' if o=='sub' else f'{k} times'
        statements.append(f'The number of {names[i]} is {rel} the number of {names[i-1]}.')
    record=dict(source_id=f'chain-{split}-{ti}-{index}-d{depth}',group_id=f'chain-{split}-{ti}-{index}',
        template=template,depth=depth,nodes=nodes,events=nodes[1:],answer=value,
        question=f'What is the number of {names[-1]}?',statements=statements,generation_seed=group+depth*100000000)
    vals={}
    for n in nodes:
        assert evaluate(n['expression'],vals)==n['value'];vals[n['node_id']]=n['value']
    assert all(0<=v<=99 for v in vals.values()) and len(record['events'])==depth
    return record


def chain_prompt(r,condition):
    e=r['events'][-1];line=render_event(r,e);rhs=line[len(e['name'])+3:].rsplit(' = ',1)[0]
    if condition=='numeric':
        prev=r['nodes'][-2]['value'];o=e['expression']['op'];c=e['expression']['args'][1]['value']
        symbol={"add":"+","sub":"-","mul":"*"}[o]
        return f"Calculation:\n{prev} {symbol} {c} = ",str(e['value'])
    q=' '.join(r['statements'])+'\nQuestion: '+r['question']+'\n'
    if condition=='answer': return q+'Answer: ',str(r['answer'])
    q+='Solution:\n'+''.join(render_event(r,x)+'\n' for x in r['events'][:-1])
    if condition=='value': return q+e['name']+' = '+rhs+' = ',str(e['value'])
    return q+e['name']+' = ',rhs+' = '+str(e['value'])


def make_case(r,demo,condition,family,index=None):
    if family=='chain':
        q,a=chain_prompt(r,condition);dq,da=chain_prompt(demo,condition);index=len(r['events'])-1
        shared=''
    else:
        q,a=prompt_and_answer(r,index,condition,include_instruction=False)
        dq,da=prompt_and_answer(demo,targets(demo)[0],condition,include_instruction=False)
        shared=r['instruction'].strip()+'\n\n' if condition!='numeric' else ''
    instruction='Give only the integer answer. Do not show your work.\n\n' if condition=='answer' else 'Complete only the unfinished calculation on one line.\n\n'
    return dict(case_id=r['source_id']+':'+condition,source_id=r['source_id'],group_id=r.get('group_id',r['source_id']),
        family=family,depth=r['depth'],template=r['template'],condition=condition,event_index=index,
        demo_id=demo['source_id'],gold=int(a) if condition!='step' else r['events'][index]['value'],gold_completion=a,
        prompt=shared+instruction+'Example:\n'+dq+da+'\n\nNew problem:\n'+q,budget=64 if condition=='step' else 16)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--upstream-root',type=Path,default=Path('../gsm_infinite'))
    p.add_argument('--split',choices=['dev','test'])
    p.add_argument('--chain-per-template',type=int)
    p.add_argument('--gsm-per-template',type=int)
    args = p.parse_args()
    default_suite = args.output is None
    if default_suite:
        args.output = Path("release_data/looping/suites/scale_test_v1")
    if args.split is None:
        args.split = "test" if default_suite else "dev"
    if args.chain_per_template is None:
        args.chain_per_template = 100 if default_suite else 3
    if args.gsm_per_template is None:
        args.gsm_per_template = 40 if default_suite else 1
    args.output.mkdir(parents=True, exist_ok=True)
    settings = dict(split=args.split, chain_per_template=args.chain_per_template,
                    gsm_per_template=args.gsm_per_template)
    info = args.output / 'manifest.json'
    if info.exists():
        previous = json.loads(info.read_text())
        if any(previous.get(k) != v for k, v in settings.items()):
            raise ValueError(f"{args.output} already contains another dataset; choose a different --output")
        if all((args.output / name).is_file() for name in ('cases.jsonl', 'records.jsonl')):
            print(f"Using existing prompts in {args.output}")
            return
    demos=[chain(3,t,77,'demo') for t in TEMPLATES]
    records=[];cases=[]
    for t,demo in zip(TEMPLATES,demos):
        for d in range(1,17):
            for i in range(args.chain_per_template):
                r=chain(d,t,i,args.split);records.append(r)
                for cond in (['answer'] if d<=8 else [])+['value','step','numeric']:
                    cases.append(make_case(r,demo,cond,'chain'))
    # Reuse independent, validated original-generator demonstrations, not model-selected examples.
    demo_file=args.output/'gsm_demos.jsonl'
    if demo_file.exists(): gd=read_jsonl(demo_file)
    else:
        gd=[]
        for ti,t in enumerate(TEMPLATES):
            for attempt in range(1000):
                seed=41000000+ti*10000+attempt
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        r=generate_upstream_record(args.upstream_root,candidate_id=seed,generation_seed=seed,split='scale_demo',op_max=2,template=t)
                except (ValueError,AssertionError,IndexError,ZeroDivisionError): continue
                if targets(r) and verify_canonical_record(r)['ok'] and all(0<=n['value']<=99 for n in r['nodes'] if n['value'] is not None):
                    gd.append(r);break
            else: raise RuntimeError('Cannot generate demonstration')
        write_jsonl(demo_file,gd)
    progress=args.output/'gsm_records.jsonl';original=read_jsonl(progress) if progress.exists() else []
    seen={r['core_id'] for r in original+gd};reject=Counter()
    with progress.open('a') as handle:
        for ti,t in enumerate(TEMPLATES):
            for d in range(2,17):
                have=sum(r['template']==t and r['depth']==d for r in original)
                base_seed=(50000000 if args.split=='dev' else 100000000)+ti*2000000+d*50000
                accepted_seeds=[r['generation_seed'] for r in original if r['template']==t and r['depth']==d]
                first=max(accepted_seeds,default=base_seed-1)-base_seed+1
                for attempt in range(first,100000):
                    if have>=args.gsm_per_template: break
                    seed=(50000000 if args.split=='dev' else 100000000)+ti*2000000+d*50000+attempt
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            r=generate_upstream_record(args.upstream_root,candidate_id=seed,generation_seed=seed,
                                split='scale_'+args.split,op_max=d,template=t)
                    except (ValueError,AssertionError,IndexError,ZeroDivisionError) as exc:
                        reject[type(exc).__name__]+=1;continue
                    actual=sum(binary_operations(e['expression']) for e in r['events'])
                    eligible=targets(r)
                    if actual!=d or not eligible or r['core_id'] in seen: continue
                    if not all(0<=n['value']<=99 for n in r['nodes'] if n['value'] is not None): continue
                    assert verify_canonical_record(r)['ok']
                    r.update(depth=d,target_index=eligible[have%len(eligible)])
                    original.append(r);seen.add(r['core_id']);have+=1
                    handle.write(json.dumps(r)+'\n');handle.flush()
                if have!=args.gsm_per_template: raise RuntimeError(f'Insufficient {t} d={d}: {have}')
                print(f'GSM {t} d={d} n={have}',flush=True)
    for r in original:
        demo=gd[TEMPLATES.index(r['template'])]
        for cond in ('value','step','numeric'):cases.append(make_case(r,demo,cond,'gsm',r['target_index']))
    records+=original
    byid={r['source_id']:r for r in records}
    for c in cases:
        row = dict(text=c['gold_completion'], stop_reason='newline')
        score = rescore(byid[c['source_id']], c, row) if c['condition'] == 'step' else integer_metrics(c, row)
        assert score['correct']
    write_jsonl(args.output/'records.jsonl',records);write_jsonl(args.output/'cases.jsonl',cases);write_jsonl(args.output/'chain_demos.jsonl',demos)
    write_json(info, dict(**settings, cases=len(cases), records=len(records)))
    print(f"Wrote {len(cases)} prompts to {args.output}", flush=True)


if __name__=='__main__': main()
