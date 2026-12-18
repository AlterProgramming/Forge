"""Dataset generation from seed/org_advance.py and hash-pinned CPU checkpoint loading."""
import collections, hashlib, io, pickle, zipfile
import numpy as np


def data():
    rng=np.random.default_rng(20261207); ds=np.arange(2,64);rng.shuffle(ds);held=np.sort(ds[:12]);seen=np.sort(ds[12:]);pool=np.array([(n,m) for m in seen for n in range(512)]);rng.shuffle(pool)
    def sample(ns,ms):
        p=np.array([(n,m) for n in ns for m in ms]);rng.shuffle(p);return p[:256]
    return dict(train=pool[:4096],seen_pairs=pool[4096:4352],unseen_divisors=sample(range(512),held),larger_n=sample(range(512,1024),seen),larger_m=sample(range(1024),range(64,128)),seen_m=seen,held_m=held)


def digest(d):
    h=hashlib.sha256()
    for k,v in d.items():h.update(k.encode());h.update(v.tobytes())
    return h.hexdigest()

SHA={
 16608408013:'2e4e4893920d11b03647201d730cfb60c30aaf1886387483efe0e2b21b6bac36',
 16608588804:'2a7cce16cca4d5556544724b84984c29f712b11fe7428af6399c9003969e9484'}
def checkpoint(path,artifact):
 with zipfile.ZipFile(path) as archive:
  if hashlib.sha256(archive.read('checkpoint.pt')).hexdigest()!=SHA[artifact]:
   raise ValueError('Wrong checkpoint')

 z=zipfile.ZipFile(path)
 f=zipfile.ZipFile(io.BytesIO(z.read('checkpoint.pt')))
 key=next(t for t in f.namelist() if t.endswith('data.pkl'))
 payload=f.read(key)

 def tensor(st,offset,size,stride,*rest):
  if np.prod(size)>2e7: raise ValueError()
  return np.ndarray(shape=size,buffer=st,dtype=st.dtype,offset=offset*st.itemsize,strides=tuple(s*st.itemsize for s in stride))
 class R(pickle.Unpickler):
  def find_class(self,mod,name):
   return {('torch._utils','_rebuild_tensor_v2'):tensor,('collections','OrderedDict'):collections.OrderedDict,('torch','FloatStorage'):'<f4',('torch','LongStorage'):'<i8',('torch','BoolStorage'):'?'}[(mod,name)]
  def persistent_load(self,obj):
   _,dt,n,device,length=obj
   return np.frombuffer(f.read(key[:-8]+'data/'+n),dtype=dt,count=length)
 q=R(io.BytesIO(payload)).load()



 assert digest(data())==q['digest']
 return q

