// Keep the same forward operator, weights, route decisions and per-tick local derivatives.
#include "onebatch.cpp"

// Pass the cotangents of all 33 carried states and the 48 generator coordinates
// between successive blocks. Discrete route/delay indices are piecewise constant.
// The "net" and last-message diagnostics have no path back to the supervised loss.
extern "C" void linked(const Model&m,Model&g,int64_t clock,const F*x,int N,
                        const Tape*tape,const F*dl,F*carry){
 // ds[-32..0] is incoming history, ds[1..N] is the current block.
 F storage[138][24]={},dh[48],dx[10]={},danchor[24]={};
 auto ds=storage+32;
 for(int h=0;h<33;h++)copy_n(carry+h*24,24,ds[N+h-32]);
 copy_n(carry+33*24,48,dh);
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
    // On entry the decaying reference was copied from the preceding final state.
    danchor[4*r+j]=F(.99)*danchor[4*r+j]+(dz2[22+j]-dz2[10+j]);
    if(a.remote[r]>=0)ds[t][4*a.remote[r]+j]+=dz[22+j];
    for(int h=0;h<2;h++){
     int p=t-a.lag[r][h],q=14+4*h+j;
     ds[p][4*((r+(h?1:5))%6)+j]+=dz[q]+dz2[q];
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
 for(int j=0;j<24;j++)ds[0][j]+=danchor[j];
 for(int h=0;h<33;h++)copy_n(ds[h-32],24,carry+24*h);
 copy_n(dh,48,carry+33*24);
}
