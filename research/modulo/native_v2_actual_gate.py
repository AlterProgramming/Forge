"""Scratch-only exact target-host gate for local silence native kernels."""
import os,pathlib,shutil,subprocess,sys,json,hashlib
import torch
P=pathlib.Path(__file__).resolve().parent
root=pathlib.Path(os.environ['GATE_ROOT']).resolve()
rate=os.environ['RATE']; ticks=int(os.environ['PARENT_TICKS'])
cp=root/'oracle_run/checkpoint.pt'
q=torch.load(cp,weights_only=True,map_location='cpu')
meta=json.loads((cp.parent/'night_summary.json').read_text())
assert q['runtime']['clock']==q['step']*105==ticks and q['rate']==float(rate)
assert hashlib.sha256(cp.read_bytes()).hexdigest()==meta['checkpoint_sha256']
assert meta['end_ticks']==ticks
def blob(p):
 b=p.read_bytes();return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
assert blob(root/'oracle_kernel.py')=='1fd140cc3fbe37dca38fda73077b75cb78064ebd'
assert blob(root/'oracle_train.py')=='b04ae7669385cd863a056287e2e0a633a01f4b1c'
def rep(s,a,b):
 assert s.count(a)==1,a
 return s.replace(a,b)
START=567000;RESET=12288
boundary=START+((q['step']-START)//RESET+1)*RESET
start=boundary-64;end=start+128;assert start>=q['step']
out=P/'gate_report';out.mkdir()
core=r'''
#include <cmath>
#include <cstring>
constexpr int K=7,H=224,I=26;
extern "C" void paired(const float* __restrict z,const float* __restrict last,const float* __restrict w,const float* __restrict b,const float* __restrict v,const float* __restrict c,const float* __restrict r,const float* __restrict rb,float g,int haslast,float* __restrict u,float* __restrict q,float* __restrict d,float* __restrict live,float* __restrict effect){
 alignas(64) float a[H],ao[H],rr[K-1],ro[K-1];
 std::memcpy(a,b,sizeof(a));std::memcpy(rr,rb,sizeof(rr));
 for(int i=0;i<14;++i){for(int j=0;j<H;++j)a[j]+=z[i]*w[i*H+j];for(int j=0;j<K-1;++j)rr[j]+=z[i]*r[i*(K-1)+j];}
 bool same=haslast;for(int i=14;i<I;++i)if(z[i]!=last[i-14])same=false;
 bool both=haslast&&!same;
 if(both){std::memcpy(ao,a,sizeof(a));std::memcpy(ro,rr,sizeof(rr));}
 for(int i=14;i<I;++i){for(int j=0;j<H;++j)a[j]+=z[i]*w[i*H+j];for(int j=0;j<K-1;++j)rr[j]+=z[i]*r[i*(K-1)+j];
 if(both){for(int j=0;j<H;++j)ao[j]+=last[i-14]*w[i*H+j];for(int j=0;j<K-1;++j)ro[j]+=last[i-14]*r[i*(K-1)+j];}}
 for(int j=0;j<H;++j)u[j]=std::tanh(a[j]);for(int j=0;j<K-1;++j)q[j]=1.0f/(1.0f+std::exp(-rr[j]));
 std::memcpy(d,c,K*4*sizeof(float));for(int aidx=0;aidx<4;++aidx)live[aidx]=0;
 for(int m=0;m<K;++m){for(int j=0;j<32;++j)for(int aidx=0;aidx<4;++aidx)d[m*4+aidx]+=u[m*32+j]*v[(m*32+j)*4+aidx];for(int aidx=0;aidx<4;++aidx)live[aidx]+=d[m*4+aidx]*(m==0?1.0f:q[m-1]);}
 for(int aidx=0;aidx<4;++aidx){live[aidx]*=g;effect[aidx]=0;}
 if(both){float old[4]={0,0,0,0},dd[K*4];std::memcpy(dd,c,sizeof(dd));for(int j=0;j<H;++j)ao[j]=std::tanh(ao[j]);for(int j=0;j<K-1;++j)ro[j]=1.0f/(1.0f+std::exp(-ro[j]));for(int m=0;m<K;++m){for(int j=0;j<32;++j)for(int aidx=0;aidx<4;++aidx)dd[m*4+aidx]+=ao[m*32+j]*v[(m*32+j)*4+aidx];for(int aidx=0;aidx<4;++aidx)old[aidx]+=dd[m*4+aidx]*(m==0?1.0f:ro[m-1]);}for(int aidx=0;aidx<4;++aidx)effect[aidx]=live[aidx]-old[aidx]*g;}
}
'''
back=r'''
constexpr int K=7,H=224,I=26,P=6;
extern "C" void gradcore(const float* __restrict grad,float gate,const float* __restrict z,const float* __restrict u,const float* __restrict q,const float* __restrict d,const float* __restrict W,const float* __restrict V,const float* __restrict R,float* __restrict dw,float* __restrict db,float* __restrict dv,float* __restrict dc,float* __restrict dr,float* __restrict drb,float* __restrict dz){
 float vg[4];for(int a=0;a<4;++a)vg[a]=grad[a]*gate;
 for(int m=0;m<K;++m){float g=(m==0?1.0f:q[m-1]),dq=0.0f;for(int a=0;a<4;++a){dq+=vg[a]*d[m*4+a];dc[m*4+a]+=vg[a]*g;}
 if(m>0){float v=dq*g*(1.0f-g);drb[m-1]+=v;for(int i=0;i<I;++i){dr[i*P+m-1]+=v*z[i];dz[i]+=v*R[i*P+m-1];}}
 float vgg[4];for(int a=0;a<4;++a)vgg[a]=vg[a]*g;
 for(int j=0;j<32;++j){int idx=m*32+j;float du=0.0f;for(int a=0;a<4;++a){float v=vgg[a];dv[idx*4+a]+=v*u[idx];du+=v*V[idx*4+a];}du*=1.0f-u[idx]*u[idx];db[idx]+=du;
 for(int i=0;i<I;++i){dw[idx*I+i]+=du*z[i];dz[i]+=du*W[idx*I+i];}}
 }
}
'''
for variant in ('original','v1','v2'):
 d=out/variant;shutil.copytree(root,d)
 k=d/'oracle_kernel.py';t=d/'oracle_train.py';s=k.read_text();tr=t.read_text()
 if variant!='original':
  s=rep(s,'k=V.shape[1];dw=np.zeros_like(W);db=','k=V.shape[1];WT=np.ascontiguousarray(W.transpose(0,2,1));dw=np.zeros_like(WT);db=')
  s=rep(s,'dw[r,i,index]+=du*z[i];dz[i]+=du*W[r,i,index]','dw[r,index,i]+=du*z[i];dz[i]+=du*WT[r,index,i]')
  s=rep(s,'return dw,db,dv,dc,dR,drb,dA,dab','return np.ascontiguousarray(dw.transpose(0,2,1)),db,dv,dc,dR,drb,dA,dab')
  a=tr.index('            for name in REG:\n                par=getattr(m,name);ma,sq=mom[name]\n');b=tr.index('            opt.step()',a)
  assert 'par[j].addcdiv_(ma[j],den,value=-.0003/(1-.9**t))' in tr[a:b]
  tr=tr[:a]+'''            for j in due.nonzero().flatten().tolist():
                t=int(cnt[j]);ps=[getattr(m,k)[j] for k in REG];ms=[mom[k][0][j] for k in REG];ss=[mom[k][1][j] for k in REG];gs=[getattr(m,k).grad[j] for k in REG]
                torch._foreach_mul_(ms,.9);torch._foreach_add_(ms,gs,alpha=.1)
                torch._foreach_mul_(ss,.999);torch._foreach_addcmul_(ss,gs,gs,value=.001)
                den=torch._foreach_sqrt(ss);torch._foreach_div_(den,math.sqrt(1-.999**t));torch._foreach_add_(den,1e-8)
                torch._foreach_addcdiv_(ps,ms,den,value=-.0003/(1-.9**t))
'''+tr[b:]
 if variant=='v2':
  for name,code in [('native_core',core),('native_backward',back)]:
   (d/(name+'.cpp')).write_text(code)
   subprocess.run(['g++','-O3','-march=native','-ffp-contract=off','-fno-fast-math','-shared','-fPIC',str(d/(name+'.cpp')),'-o',str(d/(name+'.so'))],check=True)
  s=rep(s,'@njit(cache=True)\ndef forward(','''import ctypes,pathlib
_native_dir=pathlib.Path(__file__).parent
_lib=ctypes.CDLL(str(_native_dir/'native_core.so'));paired=_lib.paired
paired.argtypes=[ctypes.c_void_p]*8+[ctypes.c_float,ctypes.c_int]+[ctypes.c_void_p]*5;paired.restype=None
_blib=ctypes.CDLL(str(_native_dir/'native_backward.so'));gradcore=_blib.gradcore
gradcore.argtypes=[ctypes.c_void_p,ctypes.c_float]+[ctypes.c_void_p]*14;gradcore.restype=None
@njit(cache=False)
def forward(''')
  s=rep(s,'k=V.shape[1]; S=np.zeros','k=V.shape[1];assert k==7 and W.shape[2]==224; S=np.zeros')
  a=s.index('            gate=gates[(clock+t)%105,r,0,0];live,u,q,d=contribution');b=s.index('            net[r]=',a)
  s=s[:a]+'''            gate=gates[(clock+t)%105,r,0,0];live=np.empty(4,np.float32);effect=np.empty(4,np.float32)
            paired(z.ctypes,last[r].ctypes,W[r].ctypes,b[r,0].ctypes,V[r].ctypes,c[r].ctypes,R[r].ctypes,rb[r,0].ctypes,gate,int(haslast),U[t,r].ctypes,Q[t,r].ctypes,Y[t,r].ctypes,live.ctypes,effect.ctypes)
            sn[r]=f(.99)*s[r]+live
'''+s[b:]
  s=rep(s,'@njit(cache=True)\ndef backward(','@njit(cache=False)\ndef backward(')
  s=rep(s,'k=V.shape[1];WT=np.ascontiguousarray','k=V.shape[1];assert k==7 and W.shape[2]==224;WT=np.ascontiguousarray')
  a=s.index('            for m in range(k):',s.index('def backward('));b=s.index('            if t>0:adj[t+32,r]+=dz[10:14]',a)
  s=s[:a]+'''            gradcore(grad.ctypes,gate,z.ctypes,u.ctypes,q.ctypes,d.ctypes,WT[r].ctypes,V[r].ctypes,R[r].ctypes,dw[r].ctypes,db[r].ctypes,dv[r].ctypes,dc[r].ctypes,dR[r].ctypes,drb[r].ctypes,dz.ctypes)
'''+s[b:]
 compile(s,str(k),'exec');k.write_text(s)
 tr=rep(tr,'import argparse,','import os, argparse,')
 tr=rep(tr,'TARGET=952381','TARGET=9523810')
 tr=rep(tr,"q['write_count']<=q['reset_count']<=CAPACITY","0<=q['write_count']<=min(q['reset_count'],CAPACITY)")
 helper='''
def _digest_tree(obj):
    h=hashlib.sha256()
    def put(x):
        if torch.is_tensor(x):
            a=x.detach().cpu().contiguous();h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode());h.update(a.numpy().tobytes())
        elif isinstance(x,np.ndarray):h.update(str(x.dtype).encode());h.update(str(x.shape).encode());h.update(x.tobytes())
        elif isinstance(x,dict):
            h.update(b'dict')
            for k,v in x.items():put(k);put(v)
        elif isinstance(x,(list,tuple)):
            h.update(str(type(x)).encode());h.update(str(len(x)).encode())
            for v in x:put(v)
        else:h.update(repr((type(x).__name__,x)).encode())
    put(obj);return h.hexdigest()
'''
 tr=rep(tr,'def main():',helper+'\ndef main():')
 tr=rep(tr,'    for i in range(first+1,a.target+1):',"""    trace=os.environ.get('GATE_TRACE')=='1'
    snapshot=os.environ.get('GATE_SNAPSHOT')=='1'
    for i in range(first+1,a.target+1):
        gate_t0=time.perf_counter()""")
 tr=rep(tr,'        m.A.grad.add_',"""        gate_raw=None;gate_hash_seconds=0.
        if trace:
            ht=time.perf_counter();gate_raw=_digest_tree({n:p.grad for n,p in m.named_parameters()});gate_hash_seconds=time.perf_counter()-ht
        m.A.grad.add_""")
 marker='        if i%1000==0 or i==a.target:'
 hook='''        if trace or snapshot:
            gate_elapsed=time.perf_counter()-gate_t0-gate_hash_seconds
            if trace:
                fields=dict(logits=z.detach(),loss=loss.item(),raw_gradients=gate_raw,gradients={n:p.grad for n,p in m.named_parameters()},model=m.state_dict(),mom=mom,optimizer=opt.state_dict(),runtime=st,cnt=cnt,step=i,position=position,baseline=baseline,routes=routes,stats=stats,items=items,coverage=coverage,region_events=region_events,boundary_events=boundary_events,reset_count=reset_count,write_count=write_count,win=win,correct=correct,window=window,loss_sum=loss_sum,grant_examples=grant_examples,grant_hits=grant_hits,item=int(item),draw=draw,exploration=ex)
                record=dict(step=i,clock=st['clock'],reset=(i-START)%RESET==0,seconds=gate_elapsed,hashes={key:_digest_tree(value) for key,value in fields.items()})
                with (P/'trace.jsonl').open('a') as fh:fh.write(json.dumps(record)+'\\n')
            if i==a.target:
                if snapshot:
                    snap=dict(model=m.state_dict(),mom=mom,optimizer=opt.state_dict(),runtime=st,cnt=cnt,step=i,position=position,rate=a.rate,parent_sha=parent_sha,digest=digest(d_full),routes=routes,stats=stats,items=items,coverage=coverage,metrics=dict(step=i,ticks=st['clock']),baseline=baseline,reset_count=reset_count,write_count=write_count,region_events=region_events,boundary_events=boundary_events)
                    verify(snap,src,d_full,a.rate,parent_sha);torch.save(snap,cp)
                return
            if i%1000==0:correct=window=grant_examples=grant_hits=0;loss_sum=0;win.zero_()
            continue
'''
 tr=rep(tr,marker,hook+marker);compile(tr,str(t),'exec');t.write_text(tr)
d=out/'original'
env=dict(os.environ,GATE_SNAPSHOT='1',GATE_TRACE='0')
if start>q['step']:subprocess.run([sys.executable,'-u','oracle_train.py','--rate',rate,'--target',str(start)],cwd=d,env=env,check=True)
cp=d/'oracle_run/checkpoint.pt';base=torch.load(cp,weights_only=True,map_location='cpu');assert base['step']==start and base['runtime']['clock']==start*105
for variant in ('v1','v2'):shutil.copyfile(cp,out/variant/'oracle_run/checkpoint.pt')
rows={}
for variant in ('original','v1','v2'):
 d=out/variant;env=dict(os.environ,GATE_TRACE='1',GATE_SNAPSHOT='0')
 subprocess.run([sys.executable,'-u','oracle_train.py','--rate',rate,'--target',str(end)],cwd=d,env=env,check=True)
 rows[variant]=[json.loads(x) for x in (d/'trace.jsonl').read_text().splitlines()];assert len(rows[variant])==128
 assert [x['step'] for x in rows[variant]]==list(range(start+1,end+1)) and sum(x['reset'] for x in rows[variant])==1
summary=dict(rate=rate,parent_ticks=ticks,scratch_start=start*105,scratch_end=end*105,steps=128,reset_step=boundary,exact={},ticks_s={},cold_first_seconds={})
for variant,rr in rows.items():
 mismatch=[{'step':a['step'],'fields':[k for k in a['hashes'] if a['hashes'][k]!=b['hashes'][k]]} for a,b in zip(rows['original'],rr) if a['hashes']!=b['hashes'] or a['clock']!=b['clock']]
 summary['exact'][variant]=not mismatch;summary[variant+'_mismatches']=mismatch
 summary['ticks_s'][variant]=127*105/sum(x['seconds'] for x in rr[1:]);summary['cold_first_seconds'][variant]=rr[0]['seconds']
summary['v2_vs_v1']=summary['ticks_s']['v2']/summary['ticks_s']['v1'];summary['pass']=all(summary['exact'].values()) and summary['v2_vs_v1']>1
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
assert summary['pass'],'Not eligible for deployment'
