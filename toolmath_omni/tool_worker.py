"""Single audited catalog-function invocation, in a resource-limited child process.
No model-written Python is evaluated. This is resource isolation, not an OS sandbox.
"""
import contextlib, importlib.util, json, os, resource, sys

def main():
    request=json.loads(sys.stdin.read())
    limit=request['memory_mb']*1024*1024
    resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    resource.setrlimit(resource.RLIMIT_CPU,(request['cpu_seconds'],request['cpu_seconds']+1))
    resource.setrlimit(resource.RLIMIT_FSIZE,(1024*1024,1024*1024))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    try:
        kwargs=request['arguments']; types=request['inputs']
        if set(kwargs)-set(types): raise ValueError('Unknown argument names')
        for name,value in list(kwargs.items()):
            if types.get(name)=='tuple' and isinstance(value,list): kwargs[name]=tuple(value)
            elif types.get(name)=='set' and isinstance(value,list): kwargs[name]=set(value)
        with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            spec=importlib.util.spec_from_file_location('catalog_tool',request['path']); module=importlib.util.module_from_spec(spec)
            sys.modules[spec.name]=module; spec.loader.exec_module(module)
            result=getattr(module,request['name'])(**kwargs)
            encoded=json.dumps(result,ensure_ascii=False,default=lambda x:sorted(x,key=repr) if isinstance(x,set) else str(x),allow_nan=False)
        cap=request['max_chars']; truncated=len(encoded)>cap
        output={'ok':True,'result':json.loads(encoded) if not truncated else encoded[:cap], 'truncated':truncated}
    except BaseException as exc:
        output={'ok':False,'error_type':type(exc).__name__,'error':str(exc)[:2000]}
    print(json.dumps(output,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
