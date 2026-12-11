import math, torch
@torch.no_grad()
def grouped_all(m,mom,cnt,due,reg):
    ps=[];ms=[];ss=[];gs=[];ds=[];vs=[]
    for j in due.nonzero().flatten().tolist():
        t=int(cnt[j]);ps.extend(getattr(m,k)[j] for k in reg);ms.extend(mom[k][0][j] for k in reg);ss.extend(mom[k][1][j] for k in reg);gs.extend(getattr(m,k).grad[j] for k in reg);ds.extend([math.sqrt(1-.999**t)]*len(reg));vs.extend([-.0003/(1-.9**t)]*len(reg))
    if not ps:return
    torch._foreach_mul_(ms,.9);torch._foreach_add_(ms,gs,alpha=.1)
    torch._foreach_mul_(ss,.999);torch._foreach_addcmul_(ss,gs,gs,value=.001)
    den=torch._foreach_sqrt(ss);torch._foreach_div_(den,ds);torch._foreach_add_(den,1e-8)
    torch._foreach_addcdiv_(ps,ms,den,vs)
