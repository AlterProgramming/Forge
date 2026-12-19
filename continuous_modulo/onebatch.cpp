// Specialization of kernel.forward for the separate-state path, no special grants.
// One stream per call. Only differentiated operations are recorded on the local tape.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef CHECK64
using F=double;
#else
using F=float;
#endif
using namespace std;
struct Model {
 F W[6][26][224],b[6][224],V[6][7][32][4],c[6][7][4],R[6][26][6],rb[6][6];
 F w0[37][64],b0[64],w2[64][48],b2[48],wx[48][10],bx[10],head[10][24],bias[10];
 // Discrete choices and rhythm schedule are frozen.
 F A[6][7][6],ab[6][6],gates[105][6];
};
struct Live {
 F hist[33][24],h[48],age[6][2],avg[6],last[6][12],net[6][4];
};
struct Unit {F z[26],u[224],q[6],d[7][4];};
struct Tape {
 Unit unit[6][2];
 int lag[6][2],remote[6];
 F in[37],a[64],hh[48],h[48],adj[10],state[24];
};
extern "C" int sizes(int k){return k==0?sizeof(Model):k==1?sizeof(Live):sizeof(Tape);}
template<int I,int O>
inline void linear(const F*x,const F (&W)[I][O],const F*b,F*y){
 memcpy(y,b,O*sizeof(F));
 for(int i=0;i<I;++i){
 #pragma omp simd
 for(int j=0;j<O;++j)y[j]+=x[i]*W[i][j];
 }
}
template<int I,int O>
inline void back(const F*x,const F (&W)[I][O],F (&gw)[I][O],F*gb,const F*dy,F*dx){
 for(int j=0;j<O;j++)gb[j]+=dy[j];
 for(int i=0;i<I;i++){
 F v=0;
 #pragma omp simd reduction(+:v)
 for(int j=0;j<O;j++){v+=dy[j]*W[i][j];gw[i][j]+=dy[j]*x[i];}
 dx[i]+=v;
 }
}
inline void apply(const Model&m,int r,Unit &a,F*out){
 linear(a.z,m.W[r],m.b[r],a.u);
 #pragma omp simd
 for(int i=0;i<224;++i)a.u[i]=tanh(a.u[i]);
 linear(a.z,m.R[r],m.rb[r],a.q);
 for(F &x:a.q)x=F(1)/(F(1)+exp(-x));
 fill(out,out+4,F(0));
 for(int k=0;k<7;k++){
  F *v=a.d[k];
  copy_n(m.c[r][k],4,v);
  for(int j=0;j<32;++j)for(int b=0;b<4;b++)v[b]+=a.u[k*32+j]*m.V[r][k][j][b];
  for(int b=0;b<4;++b)out[b]+=v[b]*(k?a.q[k-1]:F(1));
 }
}
inline void pull(const Model&m,Model&g,int r,const Unit &a,F coeff,const F*dy,F*dz){
 F du[224],dq[6];
 for(int k=0;k<7;k++){
  F dv[4],q=k?a.q[k-1]:F(1),v=0;
  for(int b=0;b<4;++b){
   dv[b]=coeff*q*dy[b];g.c[r][k][b]+=dv[b];v+=dy[b]*a.d[k][b];
  }
  if(k)dq[k-1]=v*coeff*q*(1-q);
  for(int j=0;j<32;++j){
   F f=0,u=a.u[k*32+j];
   for(int b=0;b<4;++b){g.V[r][k][j][b]+=dv[b]*u;f+=m.V[r][k][j][b]*dv[b];}
   du[k*32+j]=f*(1-u*u);
  }
 }
 back(a.z,m.W[r],g.W[r],g.b[r],du,dz);
 back(a.z,m.R[r],g.R[r],g.rb[r],dq,dz);
}
inline int choose(const Model&m,int r,int64_t tick,const F*s){
 F x[7],v[6];
 for(int j=0;j<4;j++)x[j]=s[j]/4;
 for(int j=0;j<3;j++)x[4+j]=F(2)*F(tick%(3+2*j))/F(2+2*j)-1;
 linear(x,m.A[r],m.ab[r],v);
 return int(max_element(v,v+4)-v);
}
// Histogram always stored oldest to newest across calls. The clock never rounds a problem.
extern "C" void run(const Model &m, Live &st,int64_t clock,const F*x,int N,
                    int16_t *pred,F *last_logits, Tape *tape,F *trace){
 F anchor[24],xx[10],next[24];
 copy_n(st.hist[32],24,anchor);
 Tape tmp;
 int slot=32;
 for(int t=0;t<N;++t){
  Tape &a=tape?tape[t]:tmp;
  auto now=clock+t;
  const F *s=st.hist[slot];
  if(now%11==0){
   copy_n(x,10,a.in);
   for(int j=0;j<24;j++)a.in[10+j]=s[j]/4;
   a.in[34]=1;a.in[35]=a.in[36]=0;
   linear(a.in,m.w0,m.b0,a.a);
   for(F &v:a.a)v=tanh(v);
   linear(a.a,m.w2,m.b2,a.hh);
   for(int j=0;j<48;j++){a.hh[j]=tanh(a.hh[j]);st.h[j]=(st.h[j]+a.hh[j])*F(.5);}
  }
  if(t==0||now%11==0){
   copy_n(st.h,48,a.h);
   linear(a.h,m.wx,m.bx,a.adj);
   for(int j=0;j<10;j++){a.adj[j]=tanh(a.adj[j]);xx[j]=clamp(x[j]+F(.5)*a.adj[j],F(-1),F(1));}
  }
  F mag[6],norm[6],delta[6][2];
  for(int r=0;r<6;r++){
   Unit &live=a.unit[r][0],&split=a.unit[r][1];
   F*z=live.z;
   copy_n(xx,10,z);copy_n(s+4*r,4,z+10);
   for(int side=0;side<2;side++){
    int peer=(r+(side?1:5))%6;
    int d=a.lag[r][side]=int(nearbyint(st.age[r][side]));
    int d2=d==32?31:d+1;
    const F*prev=st.hist[(slot+33-d)%33]+peer*4;
    const F*adj=st.hist[(slot+33-d2)%33]+peer*4;
    copy_n(prev,4,z+14+4*side);
    F q=0;for(int b=0;b<4;b++){F u=prev[b]-adj[b];q+=u*u;}
    delta[r][side]=sqrt(q);
   }
   int c=choose(m,r,now,s+4*r);
   int peer=a.remote[r]=c?(r+c+1)%6:-1;
   if(c)copy_n(s+peer*4,4,z+22);else fill(z+22,z+26,F(0));
   copy_n(z,22,split.z);
   for(int b=0;b<4;b++){split.z[10+b]-=anchor[4*r+b];split.z[22+b]=anchor[4*r+b];}
   F u[4],v[4],old[4],gate=m.gates[now%105][r];
   apply(m,r,live,u);apply(m,r,split,v);
   Unit prev;
   copy_n(z,14,prev.z);copy_n(st.last[r],12,prev.z+14);
   apply(m,r,prev,old);copy_n(z+14,12,st.last[r]);
   F change=0;
   for(int b=0;b<4;b++){
    F f=u[b]*gate;f+=F(.1)*(v[b]*gate-f);
    st.net[r][b]=F(.99)*st.net[r][b]+(f-old[b]*gate);
    int j=4*r+b;
    next[j]=F(.99)*s[j]+f;
    F diff=next[j]-s[j];change+=diff*diff;
    anchor[j]*=F(.99);
   }
   mag[r]=sqrt(change);norm[r]=mag[r]/(st.avg[r]+F(1e-6));
  }
  for(int r=0;r<6;r++){
   st.avg[r]=F(.99)*st.avg[r]+F(.01)*mag[r];
  }
  for(int r=0;r<6;r++){
   for(int h=0;h<2;h++){
    F v=delta[r][h]/(st.avg[(r+(h?1:5))%6]+F(1e-6));
    st.age[r][h]=clamp(st.age[r][h]+(v-norm[r])/(v+norm[r]+F(1e-6)),F(0),F(32));
   }
  }
  slot=(slot+1)%33;copy_n(next,24,st.hist[slot]);
  if(tape)copy_n(next,24,a.state);
  if(trace)copy_n(next,24,trace+24*t);
  int y=0;
  for(int j=0;j<10;++j){
   F l=m.bias[j];
   for(int b=0;b<24;++b)l+=next[b]*m.head[j][b];
   last_logits[j]=l;if(l>0)y|=1<<j;
  }
  pred[t]=y;
 }
 Live temp;
 for(int j=0;j<33;j++)copy_n(st.hist[(slot+1+j)%33],24,temp.hist[j]);
 memcpy(st.hist,temp.hist,sizeof(st.hist));
}
// Truncated backprop. The input live state and its decaying copy are constants here.
// Rounded delays and argmax routes are locally constant. No surrogate gradients.
extern "C" void gradient(const Model&m,Model&g,int64_t clock,const F*x,int N,const Tape*tape,const F*dl){
 F ds[106][24]={},dh[48]={},dx[10]={};
 for(int j=0;j<10;j++){
  g.bias[j]+=dl[j];
  for(int b=0;b<24;b++){g.head[j][b]+=dl[j]*tape[N-1].state[b];ds[N][b]+=dl[j]*m.head[j][b];}
 }
 for(int t=N-1;t>=0;t--){
  const Tape&a=tape[t];
  for(int r=0;r<6;r++){
   F gate=m.gates[(clock+t)%105][r],dz[26]={},dz2[26]={};
   const F*dy=ds[t+1]+4*r;
   pull(m,g,r,a.unit[r][0],gate*F(.9),dy,dz);
   pull(m,g,r,a.unit[r][1],gate*F(.1),dy,dz2);
   for(int j=0;j<10;j++)dx[j]+=dz[j]+dz2[j];
   for(int j=0;j<4;j++){
    ds[t][4*r+j]+=F(.99)*dy[j]+dz[10+j]+dz2[10+j];
    if(a.remote[r]>=0)ds[t][4*a.remote[r]+j]+=dz[22+j];
    for(int h=0;h<2;h++){
     int p=t-a.lag[r][h],q=14+4*h+j;
     if(p>=0)ds[p][4*((r+(h?1:5))%6)+j]+=dz[q]+dz2[q];
    }
   }
  }
  if(t==0||(clock+t)%11==0){
   F da[10];
   for(int j=0;j<10;j++){
    F v=a.adj[j];da[j]=abs(x[j]+F(.5)*v)<1?F(.5)*(1-v*v)*dx[j]:0;dx[j]=0;
   }
   back(a.h,m.wx,g.wx,g.bx,da,dh);
  }
  if((clock+t)%11==0){
   F dg[48],du[64]={},di[37]={};
   for(int j=0;j<48;j++){dg[j]=F(.5)*dh[j]*(1-a.hh[j]*a.hh[j]);dh[j]*=F(.5);}
   back(a.a,m.w2,g.w2,g.b2,dg,du);
   for(int j=0;j<64;j++)du[j]*=1-a.a[j]*a.a[j];
   back(a.in,m.w0,g.w0,g.b0,du,di);
   for(int j=0;j<24;j++)ds[t][j]+=di[10+j]/4;
  }
 }
}
