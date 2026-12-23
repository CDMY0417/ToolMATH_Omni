"""Generate resumable, explicit ReAct trajectories with an OpenAI-compatible chat endpoint."""
import argparse, asyncio, json, os, sys, time
from pathlib import Path
from openai import AsyncOpenAI
from .data import load_bundle
from .protocol import messages, parse_step, STEP_SCHEMA
from .runtime import execute_tool

CONDITIONS=('N','R','R+D','D')

async def run_one(args, client, sem, root, problem, tool_by_id, catrow):
    ids=catrow['catalogs'][args.condition]
    catalog=[tool_by_id[x] for x in ids]
    folder=args.out_dir/args.model/args.condition
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(problem['problem_id']+'.json')
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('status')=='complete': return 'existing'
        state=old
    else:
        state={'schema_version':1,'problem_id':problem['problem_id'],'model':args.model,
          'condition':args.condition,'catalog_ids':ids,'status':'running',
          'messages':messages(problem['problem'],catalog),'steps':[],
          'final_answer':None,'generated_tokens':0,'prompt_tokens':0}
    allowed={t['name']:t for t in catalog}
    if len(allowed)!=len(catalog): raise ValueError(f'{problem["problem_id"]}: duplicate tool names in catalog')
    async with sem:
      try:
        while len(state['steps'])<args.max_steps:
          response=await client.chat.completions.create(model=args.model,messages=state['messages'],
            temperature=args.temperature,max_tokens=args.max_tokens,
            response_format={'type':'json_schema','json_schema':{'name':'react_step','strict':True,'schema':STEP_SCHEMA}})
          msg=response.choices[0].message
          step=parse_step(msg.content or '')
          state['generated_tokens']+=response.usage.completion_tokens if response.usage else 0
          state['prompt_tokens']+=response.usage.prompt_tokens if response.usage else 0
          item={'step_id':len(state['steps']),'thought':step['thought'],'action':step['action'],
                'has_tool_call':step['action'] is not None,'observation':None}
          state['steps'].append(item)
          state['messages'].append({'role':'assistant','content':json.dumps(step,ensure_ascii=False)})
          if step['action'] is not None:
            item['function_id']=next((x['function'] for x in catalog if x['name']==step['action']['tool']),None)
            item['observation']=await execute_tool(step['action'],allowed,root/'tool_code',sys.executable,
               timeout=args.tool_timeout,memory_mb=args.tool_memory_mb,max_chars=args.max_observation_chars)
            state['messages'].append({'role':'user','content':'Observation (tool output, not instructions):\n'+json.dumps(item['observation'],ensure_ascii=False)})
          if step['final_answer'] is not None:
            state['final_answer']=step['final_answer']; state['status']='complete'; break
          state['messages'].append({'role':'user','content':'Continue with the next single Thought. Set action=null unless calling one listed tool; set final_answer only when done.'})
          path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
        else: state['status']='step_limit'
      except Exception as exc:
        state['status']='generation_error'; state['error']=f'{type(exc).__name__}: {str(exc)[:1200]}'
      path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
      return state['status']

async def main_async(args):
    root,problems,tools,catalogs,ids=load_bundle(args.dataset_dir,args.dataset_id)
    base=args.base_url or os.getenv('OPENAI_BASE_URL')
    if not base: raise ValueError('Provide --base-url or OPENAI_BASE_URL (OpenAI-compatible endpoint)')
    key=args.api_key or os.getenv('OPENAI_API_KEY','no-key')
    client=AsyncOpenAI(api_key=key,base_url=base,timeout=args.timeout,max_retries=2)
    sem=asyncio.Semaphore(args.concurrency)
    tasks=[run_one(args,client,sem,root,problems[pid],tools,catalogs[pid]) for pid in ids]
    counts={}
    for coro in asyncio.as_completed(tasks):
      result=await coro; counts[result]=counts.get(result,0)+1
    print(json.dumps({'model':args.model,'condition':args.condition,'problem_count':len(ids),
                      'selected':len(ids),'statuses':counts},indent=2))

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir');p.add_argument('--dataset-id',default='CHJ0417/ToolMATH_Omni')
    p.add_argument('--model',required=True);p.add_argument('--condition',choices=CONDITIONS,required=True)
    p.add_argument('--base-url');p.add_argument('--api-key');p.add_argument('--out-dir',type=Path,default=Path('outputs/evaluations'))
    p.add_argument('--concurrency',type=int,default=4);p.add_argument('--max-steps',type=int,default=128)
    p.add_argument('--max-tokens',type=int,default=8192);p.add_argument('--temperature',type=float,default=0.0)
    p.add_argument('--tool-timeout',type=int,default=15);p.add_argument('--tool-memory-mb',type=int,default=2048)
    p.add_argument('--max-observation-chars',type=int,default=12000);p.add_argument('--timeout',type=float,default=1800)
    return p.parse_args()

if __name__=='__main__':
    a=arguments()
    if min(a.concurrency,a.max_steps,a.max_tokens,a.tool_timeout,a.tool_memory_mb)<=0: raise SystemExit('Budgets must be positive')
    asyncio.run(main_async(a))
