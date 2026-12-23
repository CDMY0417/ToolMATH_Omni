"""Aggregate accuracy, answer-path tool utilization, and conditional abstention with bootstrap CIs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .data import load_bundle

CONDS=('N','R','R+D','D')
B=10000
def interval(values,seed):
 x=np.asarray(values,dtype=float)
 if not len(x):return (None,None)
 rng=np.random.default_rng(seed);means=np.empty(B)
 for st in range(0,B,250):
  k=min(250,B-st);means[st:st+k]=x[rng.integers(0,len(x),size=(k,len(x)))].mean(axis=1)
 return tuple(float(v) for v in np.quantile(means,[.025,.975]))
def dump_csv(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def main():
 global B
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-dir');p.add_argument('--dataset-id',default='CHJ0417/ToolMATH_Omni')
 p.add_argument('--eval-dir',type=Path,default=Path('outputs/evaluations'));p.add_argument('--grade-dir',type=Path,default=Path('outputs/grades'))
 p.add_argument('--dag-dir',type=Path,default=Path('outputs/dags'));p.add_argument('--out-dir',type=Path,default=Path('outputs/metrics'))
 p.add_argument('--bootstrap',type=int,default=10000);p.add_argument('--seed',type=int,default=20261223);a=p.parse_args()
 B=a.bootstrap
 _,problems,_,_,ids=load_bundle(a.dataset_dir,a.dataset_id)
 models=sorted(x.name for x in a.eval_dir.iterdir() if x.is_dir())
 per=[];summary=[];accdiff=[];abst=[]
 for mi,model in enumerate(models):
  condition_data={}
  for ci,cond in enumerate(CONDS):
   good=[];scores=[];ts=[];cus=[];es=[];rs=[];calls=[];trace_calls={}
   for pid in ids:
    gp=a.grade_dir/model/cond/(pid+'.json');ep=a.eval_dir/model/cond/(pid+'.json');dp=a.dag_dir/model/cond/(pid+'.json')
    if not ep.exists():continue
    trace=json.loads(ep.read_text());trace_calls[pid]=sum(1 for s in trace.get('steps',[]) if s.get('action') is not None)
    grade=json.loads(gp.read_text()) if gp.exists() else {}
    verdict=grade.get('verdict') if grade.get('status')=='complete' else None
    if verdict in ('correct','incorrect'):scores.append((pid,float(verdict=='correct')))
    if not dp.exists():continue
    dag=json.loads(dp.read_text())
    if dag.get('status')!='complete':continue
    nodes=dag['nodes'];anc=set(dag.get('answer_ancestor_indices',[]))
    E=sum(1 for i in anc if nodes[i].get('representation')=='tool' and nodes[i].get('is_reference_tool',True))
    R=sum(1 for i in anc if nodes[i].get('representation')=='reasoning' and not nodes[i].get('is_distractor_call',False))
    A=sum(1 for s in trace.get('steps',[]) if s.get('action') is not None)
    tss=E/(E+R) if E+R else 0.;cur=E/A if A else 0.
    rec={'model':model,'catalog':cond,'problem_id':pid,'correct':int(verdict=='correct') if verdict in ('correct','incorrect') else '',
      'grade_verdict':verdict or 'pending_or_missing','E':E,'R':R,'A':A,
      'TSS':tss,'CUR':cur,'no_call':int(A==0),'dag_status':'complete'}
    per.append(rec);good.append(rec);ts.append(tss);cus.append(cur);es.append(E);rs.append(R);calls.append(A)
   condition_data[cond]={'scores':dict(scores),'dag':{r['problem_id']:r for r in good},'trace_calls':trace_calls}
   n=len(scores); correct=sum(v for _,v in scores)
   lo,hi=interval([v for _,v in scores],a.seed+mi*100+ci)
   summary.append({'model':model,'catalog':cond,'n_scored':n,'accuracy_pct':100*correct/n if n else None,
     'accuracy_ci95_low':100*lo if lo is not None else None,'accuracy_ci95_high':100*hi if hi is not None else None,
     'n_dag':len(good),'TSS_pct':100*np.mean(ts) if ts else None,
     'TSS_ci95_low':100*interval(ts,a.seed+mi*100+ci+20)[0] if ts else None,
     'TSS_ci95_high':100*interval(ts,a.seed+mi*100+ci+20)[1] if ts else None,
     'CUR_pct':100*np.mean(cus) if cus else None,
     'CUR_ci95_low':100*interval(cus,a.seed+mi*100+ci+40)[0] if cus else None,
     'CUR_ci95_high':100*interval(cus,a.seed+mi*100+ci+40)[1] if cus else None,
     'mean_E':float(np.mean(es)) if es else None,'mean_R':float(np.mean(rs)) if rs else None,'mean_A':float(np.mean(calls)) if calls else None})
  # Paired accuracy differences on problems with resolved grades in both catalogs.
  for left,right in [('R','N'),('R+D','R'),('D','N')]:
   x=condition_data[left]['scores'];y=condition_data[right]['scores'];common=sorted(set(x)&set(y))
   delta=[x[pid]-y[pid] for pid in common];lo,hi=interval(delta,a.seed+mi*1000+len(accdiff))
   accdiff.append({'model':model,'comparison':f'{left} - {right}','n_paired':len(delta),
       'difference_pp':100*np.mean(delta) if delta else None,'ci95_low_pp':100*lo if lo is not None else None,
       'ci95_high_pp':100*hi if hi is not None else None})
  # Conditional abstention: among N-correct problems, did D abstain and preserve correctness?
  nmap=condition_data['N']['scores'];dmap=condition_data['D']['scores'];
  d_calls=condition_data['D']['trace_calls']
  eligible=sorted(pid for pid,v in nmap.items() if v==1 and pid in dmap and pid in d_calls)
  no=[d_calls[pid]==0 for pid in eligible]
  saved=[no[i] and dmap[pid]==1 for i,pid in enumerate(eligible)]
  def pct_ci(xs,seed):
   if not xs:return (None,None)
   lo,hi=interval(xs,seed);return 100*lo,100*hi
  alo,ahi=pct_ci(no,a.seed+mi*2000);slo,shi=pct_ci(saved,a.seed+mi*2000+1)
  abst.append({'model':model,'n_N_correct_with_D_grade_and_D_DAG':len(eligible),
    'no_call_rate_pct':100*np.mean(no) if no else None,'no_call_ci95_low':alo,'no_call_ci95_high':ahi,
    'no_call_and_correct_rate_pct':100*np.mean(saved) if saved else None,
    'no_call_and_correct_ci95_low':slo,'no_call_and_correct_ci95_high':shi,
    'TAR_minus_SAR_pp':100*(np.mean(no)-np.mean(saved)) if no else None})
 dump_csv(a.out_dir/'per_problem.csv',per);dump_csv(a.out_dir/'summary.csv',summary)
 dump_csv(a.out_dir/'paired_accuracy_differences.csv',accdiff);dump_csv(a.out_dir/'conditional_abstention.csv',abst)
 md=['# ToolMATH Omni metrics','',f'Problems: {len(ids)}; bootstrap resamples: {B}; seed: {a.seed}.',
  'Accuracy uses resolved grades; ungradable/missing grades are excluded and reported through `n_scored`. TSS = E/(E+R), CUR = E/A; both are unweighted per-problem means over completed DAGs. E is answer-ancestor reference tool calls; R is answer-ancestor reasoning nodes excluding distractor-call context nodes; A is all actual calls.',
  '', '## Accuracy, TSS, and CUR','', '| Model | Catalog | Scored n | Accuracy % (95% CI) | DAG n | TSS % (95% CI) | CUR % (95% CI) | Mean E/R/A |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in summary:
  def fmt(x):return 'NA' if x is None else f'{x:.2f}'
  md.append(f"| {r['model']} | {r['catalog']} | {r['n_scored']} | {fmt(r['accuracy_pct'])} ({fmt(r['accuracy_ci95_low'] )}, {fmt(r['accuracy_ci95_high'])}) | {r['n_dag']} | {fmt(r['TSS_pct'])} ({fmt(r['TSS_ci95_low'])}, {fmt(r['TSS_ci95_high'])}) | {fmt(r['CUR_pct'])} ({fmt(r['CUR_ci95_low'])}, {fmt(r['CUR_ci95_high'])}) | {fmt(r['mean_E'])}/{fmt(r['mean_R'])}/{fmt(r['mean_A'])} |")
 md+=['','## Paired catalog accuracy changes','','| Model | Comparison | n paired | Difference pp (95% CI) |','|---|---|---:|---:|']
 for r in accdiff:md.append(f"| {r['model']} | {r['comparison']} | {r['n_paired']} | {fmt(r['difference_pp'])} ({fmt(r['ci95_low_pp'])}, {fmt(r['ci95_high_pp'])}) |")
 md+=['','## Conditional abstention in D among N-correct problems','','| Model | Eligible n | No-call rate % (95% CI) | No-call and correct % (95% CI) | TAR − SAR pp |','|---|---:|---:|---:|---:|']
 for r in abst:md.append(f"| {r['model']} | {r['n_N_correct_with_D_grade_and_D_DAG']} | {fmt(r['no_call_rate_pct'])} ({fmt(r['no_call_ci95_low'])}, {fmt(r['no_call_ci95_high'])}) | {fmt(r['no_call_and_correct_rate_pct'])} ({fmt(r['no_call_and_correct_ci95_low'])}, {fmt(r['no_call_and_correct_ci95_high'])}) | {fmt(r['TAR_minus_SAR_pp'])} |")
 a.out_dir.mkdir(parents=True,exist_ok=True);(a.out_dir/'RESULTS.md').write_text('\n'.join(md)+'\n')
 print(json.dumps({'out_dir':str(a.out_dir),'models':models,'problem_count':len(ids),'resamples':B}))
if __name__=='__main__':main()
