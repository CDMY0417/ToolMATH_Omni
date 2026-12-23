"""Load the public dataset bundle from disk or Hugging Face Hub."""
import json
import os
from pathlib import Path

DATASET_ID = 'CHJ0417/ToolMATH_Omni'

def resolve_data_dir(path=None, repo_id=DATASET_ID):
    if path:
        p = Path(path).expanduser().resolve()
        if not (p/'manifest.json').exists(): raise FileNotFoundError(f'Not a ToolMATH dataset bundle: {p}')
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo_id, repo_type='dataset',
                                  allow_patterns=['manifest.json','README.md','data/*.jsonl',
                                                  'resources/*.jsonl','tool_code/*.py']))

def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def load_bundle(path=None, repo_id=DATASET_ID):
    root=resolve_data_dir(path,repo_id)
    viewer_rows=list(rows(root/'data/train.jsonl'))
    problems={r['problem_id']:{k:r[k] for k in ('problem_id','source_id','domain','difficulty','problem','answer')}
              for r in viewer_rows}
    tools={r['tool_id']:r for r in rows(root/'resources/tool_registry.jsonl')}
    catalogs={r['problem_id']:{'reference_tool_ids':r['reference_tool_ids'],
        'distractor_tool_ids':r['distractor_tool_ids'],'catalogs':r['catalogs']} for r in viewer_rows}
    ordered=sorted(viewer_rows,key=lambda r:r['order'])
    problem_ids=[r['problem_id'] for r in ordered]
    if len(problems)!=2538 or set(problems)!=set(catalogs): raise ValueError('Dataset problem/catalog mismatch')
    if any(fid not in tools for c in catalogs.values() for ids in c['catalogs'].values() for fid in ids):
        raise ValueError('Catalog references a missing tool')
    return root,problems,tools,catalogs,problem_ids
