// Nonogram solver: windowed line-solving DP, queue propagation, DFS with probing; budgets count line solves, not time.
import{mkdirSync,readdirSync,readFileSync,writeFileSync}from'node:fs';
const I=process.env.MAKEFUN_INPUT_DIR??'/input',O=process.env.MAKEFUN_OUTPUT_DIR??'/output';
let work=0;
function solve(W,H,cl,budget){
const N=W*H,L=W+H,n0=Math.max(W,H),len=new Int32Array(L),st=new Int32Array(L),sd=new Int32Array(L),off=new Int32Array(L),kk=new Int32Array(L),ao=new Int32Array(L),sl=new Int32Array(L),T=cl.reduce((s,c)=>s+c.length,0),C=new Int32Array(T),mp=new Int32Array(T+L),ms=new Int32Array(T+L);
let mk=0,o=0;
for(let l=0;l<L;l++){const c=cl[l],k=c.length,a=o+l;off[l]=o;kk[l]=k;ao[l]=a;if(k>mk)mk=k;len[l]=l<H?W:H;st[l]=l<H?l*W:l-H;sd[l]=l<H?1:W;
for(let j=1;j<=k;j++)mp[a+j]=mp[a+j-1]+c[j-1]+(j>1);
for(let j=k-1;j>=0;j--)ms[a+j]=ms[a+j+1]+c[j]+(j<k-1);
sl[l]=len[l]-ms[a];for(const v of c)C[o++]=v}
const lc=new Int8Array(n0+1),E=new Int32Array(n0+2),A=new Uint8Array((mk+2)*(n0+2)),B=new Uint8Array(A.length),D=new Int32Array(n0+2),Q=new Int32Array(L),inQ=new Uint8Array(L),ch=new Int32Array(N);
let qh=0,qn=0,tr=0,nch=0;
const push=l=>{if(!inQ[l]){inQ[l]=1;let t=qh+qn;if(t>=L)t-=L;Q[t]=l;qn++}};
const pc=p=>{const y=p/W|0;push(y);push(H+p-y*W)};
const ls=(g,l)=>{work++;
const n=len[l],s0=st[l],d=sd[l],k=kk[l],co=off[l],a=ao[l],n1=n+1;let u=0;E[0]=0;
for(let i=0,p=s0;i<n;i++,p+=d){const v=g[p];lc[i]=v;E[i+1]=E[i]+(v==2);if(!v)u++}
if(!u){let j=0,r=0;for(let i=0;i<=n;i++)if(i<n&&lc[i]==1)r++;else if(r){if(j>=k||C[co+j]!=r)return 0;j++;r=0}return j==k}
const z=(k+1)*n1;A.fill(0,0,z);A[0]=1;let jl=1,jh=0;
for(let i=1;i<=n;i++){const c=lc[i-1];A[i]=c!=1&&A[i-1]?1:0;
while(jh<k&&mp[a+jh+1]<=i)jh++;while(jl<=k&&i+ms[a+jl]>n)jl++;
for(let j=jl;j<=jh;j++){const r=j*n1;let v=0;if(c!=1&&A[r+i-1])v=1;else{const s=i-C[co+j-1];if(s>=0&&E[i]==E[s]){if(s==0){if(j==1)v=1}else if(lc[s-1]!=1&&A[r-n1+s-1])v=1}}A[r+i]=v}}
if(!A[k*n1+n])return 0;
B.fill(0,0,z);const kr=k*n1;B[kr+n]=1;let bh=k-1,bl=k;
for(let i=n-1;i>=0;i--){const c=lc[i];B[kr+i]=c!=1&&B[kr+i+1]?1:0;
while(bl>0&&n-i>=ms[a+bl-1])bl--;while(bh>=0&&mp[a+bh]>i)bh--;
for(let j=bh;j>=bl;j--){const r=j*n1;let v=0;if(c!=1&&B[r+i+1])v=1;else{const e=i+C[co+j];if(e<=n&&E[e]==E[i]){if(e==n){if(j==k-1)v=1}else if(lc[e]!=1&&B[r+n1+e+1])v=1}}B[r+i]=v}}
D.fill(0,0,n+1);
for(let j=0;j<k;j++){const b=C[co+j],ar=j*n1,br=ar+n1,hi=n-ms[a+j];
for(let s=j?mp[a+j]+1:0;s<=hi;s++){const e=s+b;if(E[e]!=E[s])continue;
if(s==0){if(j)continue}else if(lc[s-1]==1||!A[ar+s-1])continue;
if(e==n){if(j!=k-1)continue}else if(lc[e]==1||!B[br+e+1])continue;D[s]++;D[e]--}}
let acc=0;
for(let i=0,p=s0;i<n;i++,p+=d){acc+=D[i];if(lc[i])continue;const f=acc>0;let e=0;
for(let j=0;j<=k;j++)if(A[j*n1+i]&&B[j*n1+i+1]){e=1;break}
if(f&&e)continue;if(!f&&!e)return 0;g[p]=f?1:2;if(tr)ch[nch++]=p;push(l<H?H+i:i)}
return 1};
const prop=g=>{while(qn){const l=Q[qh];if(++qh>=L)qh=0;qn--;inQ[l]=0;if(!ls(g,l)){while(qn){inQ[Q[qh]]=0;if(++qh>=L)qh=0;qn--}qh=0;return 0}}return 1};
const probe=(g,t,p,v)=>{t.set(g);t[p]=v;pc(p);tr=1;nch=0;const ok=prop(t);tr=0;return ok?nch+1:-1};
const root=new Int8Array(N);for(let l=0;l<L;l++)push(l);if(!prop(root))return null;
const lim=work+budget,K=Math.min(1000,N),cP=new Int32Array(K),cS=new Int32Array(K),kn=new Int32Array(L),tF=new Int8Array(N),tE=new Int8Array(N),SG=[],SP=[],SV=[];
let cur=root;
for(;;){if(work>lim)return null;
if(cur){const g=cur;let dead=0,bp=-1,bv=1;
for(;;){kn.fill(0);let u=0;
for(let y=0,p=0;y<H;y++)for(let x=0;x<W;x++,p++)if(g[p]){kn[y]++;kn[H+x]++}else u++;
if(!u)return g;
// Probe the K unknown cells whose lines are most constrained (known cells minus slack).
let nc=0;
for(let y=0,p=0;y<H;y++)for(let x=0;x<W;x++,p++){if(g[p])continue;const sc=kn[y]+kn[H+x]-sl[y]-sl[H+x];if(nc==K&&sc<=cS[K-1])continue;
let i=nc<K?nc++:K-1;while(i>0&&cS[i-1]<sc){cS[i]=cS[i-1];cP[i]=cP[i-1];i--}cS[i]=sc;cP[i]=p}
let forced=0,bs=-1;bp=-1;
for(let c=0;c<nc;c++){if(work>lim)break;const p=cP[c];if(g[p])continue;
const nf=probe(g,tF,p,1),ne=probe(g,tE,p,2);
if(nf<0&&ne<0){dead=1;break}
if(nf<0||ne<0){g.set(nf<0?tE:tF);forced=1;continue}
let m=0;for(let t=0;t<nch;t++){const q=ch[t];if(!g[q]&&tF[q]==tE[q]){g[q]=tE[q];pc(q);m++}}
if(m){if(!prop(g)){dead=1;break}forced=1;continue}
const sc=Math.min(nf,ne)*8192+Math.max(nf,ne);if(sc>bs){bs=sc;bp=p;bv=nf>=ne?1:2}}
if(dead||work>lim||!forced)break}
if(work>lim)return null;
if(!dead&&bp<0)continue;
if(!dead){const h=g.slice();h[bp]=bv;SG.push(g);SP.push(bp);SV.push(3-bv);pc(bp);cur=prop(h)?h:null;continue}
cur=null;continue}
if(!SG.length)return null;
const g=SG.pop(),p=SP.pop();g[p]=SV.pop();pc(p);cur=prop(g)?g:null}}
const out=(W,H,g)=>{let s='';for(let y=0;y<H;y++){for(let x=0;x<W;x++)s+=g&&g[y*W+x]==1?'#':'.';s+='\n'}return s};
const P=[];
for(const id of readdirSync(I).sort()){const t=readFileSync(I+'/'+id+'/puzzle.txt','utf8').split('\n'),[W,H]=t[0].trim().split(/\s+/).map(Number),cl=[];
for(let i=1;i<=H+W;i++)cl.push((t[i]||'').trim().split(/\s+/).map(Number).filter(v=>v>0));
P.push({id,W,H,cl});mkdirSync(O+'/'+id,{recursive:true});writeFileSync(O+'/'+id+'/solution.txt',out(W,H,null))}
// Smallest first; up to 50 a side weighs 3, larger 1; each takes its weight's part of the work left.
P.sort((a,b)=>a.W*a.H-b.W*b.H||(a.id<b.id?-1:1));
const wt=q=>q.W*q.H<=2600?3:1;let rem=900000,ws=0;for(const q of P)ws+=wt(q);
for(const q of P){const w=wt(q),sh=Math.max(0,Math.floor(rem*w/ws));ws-=w;work=0;const g=solve(q.W,q.H,q.cl,sh);rem-=work;if(g)writeFileSync(O+'/'+q.id+'/solution.txt',out(q.W,q.H,g))}
