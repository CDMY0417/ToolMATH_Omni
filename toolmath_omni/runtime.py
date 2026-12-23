import asyncio, json, os, signal, sys, tempfile
from pathlib import Path

async def execute_tool(action,allowed,function_dir,tool_python,timeout=15,memory_mb=2048,max_chars=12000):
    tool=allowed.get(action['tool'])
    if tool is None: return {'ok':False,'error_type':'UnavailableTool','error':'Tool is not in this catalog.'}
    request={'path':str((function_dir/tool['function']).resolve()),'name':tool['name'],'inputs':tool['inputs'],
             'arguments':action['arguments'],'memory_mb':memory_mb,'cpu_seconds':max(1,int(timeout)), 'max_chars':max_chars}
    # No API credentials, CUDA devices, source answers, or model state are passed to the child.
    env={'PATH':os.environ.get('PATH','/usr/bin:/bin'),'LANG':'C.UTF-8','CUDA_VISIBLE_DEVICES':'',
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    with tempfile.TemporaryDirectory(prefix='omni2_tool_') as cwd:
        proc=await asyncio.create_subprocess_exec(tool_python,str(Path(__file__).with_name('tool_worker.py')),
            stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE,
            env=env,cwd=cwd,start_new_session=True)
        try:
            stdout,stderr=await asyncio.wait_for(proc.communicate(json.dumps(request).encode()),timeout+2)
        except (asyncio.TimeoutError,asyncio.CancelledError) as exc:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            await proc.wait()
            if isinstance(exc,asyncio.CancelledError): raise
            return {'ok':False,'error_type':'ToolTimeout','error':f'Tool exceeded {timeout+2}s wall time.'}
        if proc.returncode: return {'ok':False,'error_type':'ToolProcessError','returncode':proc.returncode,'error':stderr.decode(errors='replace')[-2000:]}
        try: return json.loads(stdout)
        except ValueError: return {'ok':False,'error_type':'InvalidToolOutput','error':stdout.decode(errors='replace')[:2000]}
