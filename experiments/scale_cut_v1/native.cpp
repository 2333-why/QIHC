// All times use steady_clock. No target solution, reference score or bound is passed in.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#include <utility>
#include <immintrin.h>
#include "heuristics/maxcut/burer2002.h"
#include "heuristics/maxcut/duarte2005.h"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace std;
using Clock = chrono::steady_clock;
using Bits = vector<int>;
struct Edge {int u,v,w;};
struct Pair {int j,w;};
static double millis(Clock::time_point t) {
    return chrono::duration<double,milli>(Clock::now()-t).count();
}
struct RNG {
    uint64_t x;
    explicit RNG(uint64_t seed): x(seed) {}
    uint32_t operator()(){
        uint64_t a=x;
        x=6364136223846793005ULL*x+1442695040888963407ULL;
        uint32_t s=uint32_t(((a>>18)^a)>>27),r=uint32_t(a>>59);
        return (s>>r)|(s<<((-r)&31));
    }
    int pick(int hi) {return int((uint64_t((*this)())*hi)>>32);}
    void perm(Bits& v){for(int i=int(v.size())-1;i>0;--i)swap(v[i],v[pick(i+1)]);}
    int spin(){return pick(2)*2-1;}
};
struct Graph {
    int n,m,radius=0;
    const Edge* e;
    vector<Pair> a;
    Bits off;
    double rms;
    Graph(int n,int m,const Edge *e):n(n),m(m),e(e),a(2*m),off(n+1,0) {
        double squares=0;
        for(int t=0;t<m;++t){
            auto [u,v,w]=e[t];
            if(u<0 || u>=v || v>=n || !w || abs(w)>4096)throw invalid_argument("edges");
            ++off[u+1]; ++off[v+1]; squares+=double(w)*w;
        }
        rms=sqrt(2*squares/n);
        partial_sum(off.begin(),off.end(),off.begin());
        Bits cur=off, deg(n,0);
        for(int t=0;t<m;++t){
            auto [u,v,w]=e[t];
            a[cur[u]++]={v,w}; a[cur[v]++]={u,w};
            deg[u]+=abs(w);deg[v]+=abs(w);
        }
        radius=*max_element(deg.begin(),deg.end());
    }
    int field(int i,const Bits& x)const {
        int h=0;
        for(int j=off[i];j<off[i+1];++j)h+=a[j].w*x[a[j].j];
        return h;
    }
    int score(const Bits& x)const {
        int v=0;
        for(int t=0;t<m;++t) v+=int(x[e[t].u]!=x[e[t].v])*e[t].w;
        return v;
    }
    // A proper coloring sorted by decreasing degree. Each class is conditionally independent.
    vector<Bits> blocks()const{
        Bits order(n), color(n,-1), used(n+1,-1);
        iota(order.begin(),order.end(),0);
        stable_sort(order.begin(),order.end(),[&](int i,int j){
            return off[i+1]-off[i]>off[j+1]-off[j];
        });
        vector<Bits> out;
        for(int i:order){
            for(int t=off[i];t<off[i+1];++t){
                int c=color[a[t].j]; if(c>=0)used[c]=i;
            }
            int c=0;while(used[c]==i)++c;
            if(c==int(out.size()))out.push_back({});
            out[c].push_back(i); color[i]=c;
        }
        return out;
    }
};
// Store full assignments at strict improvements. Flatten only on return.
struct Event {double ms;int score; Bits x;};
struct Log {
    Clock::time_point start;
    int n, best, sample;
    double budget;
    long long visits=0;
    vector<Event> history;
    explicit Log(const Graph& g,const Bits& warm,double ms):n(g.n),best(g.score(warm)),
        sample(best),budget(ms){ history.push_back({0,best,warm}); }
    double now()const{return millis(start);}
    void begin(){start=Clock::now();}
    bool more()const{return now()<budget;}
    void save(int v,const Bits& x){
        if(v<=best)return;
        best=v;
        history.push_back({now(),v,x});
    }
};
struct ReportMQ : MaxCutCallback {
    Log &l;
    explicit ReportMQ(Log &l) : l(l) {}
    bool Report(const MaxCutSimpleSolution& s,bool better,double t) override{
        if(better)l.save(int(lround(s.get_weight())),s.get_assignments());
        return l.more();
    }
    bool Report(const MaxCutSimpleSolution& s,bool better,double t,int) override{
        return Report(s,better,t);
    }
};
static void mq_run(const Graph& g,Log& l,int method,unsigned seed){
    vector<Instance::InstanceTuple> edges;
    edges.reserve(g.m);
    for(int t=0;t<g.m;++t){
        auto [i,j,w]=g.e[t];
        edges.push_back({{i+1,j+1},double(w)});
    }
    MaxCutInstance inst(edges,g.n);
    ReportMQ cb(l);
    srand(seed);
    l.begin();
    if(method==1) Burer2002 obj(inst,l.budget/1000,false,&cb);
    else Duarte2005 obj(inst,l.budget/1000,false,&cb);
}
static uint32_t probability(double p) {
    // 31 random bits allow signed SIMD threshold comparisons.
    return uint32_t(min<double>(2147483647.,floor(p*2147483648.+.5)));
}
// A read-only observer may archive a completed sweep. It cannot consume sampler RNG.
struct NoObserver { template<class... T> void operator()(const T&...)const{} };
template<class Observer=NoObserver,class Record=Log>
static void single(const Graph& g,Record& l,RNG& r,int slow,Observer observe=Observer()){
    Bits x(g.n),order(g.n);
    vector<uint32_t> th(g.radius+1);
    iota(order.begin(),order.end(),0);
    for(int it=0;l.more();++it){
        const int sweeps=min(2048,(slow?64:8)<<min(it,8));
        for(int& v:x)v=r.spin();
        int score=g.score(x); l.save(score,x);
        for(int z=0;z<sweeps;++z){
            const double T0=max(1.,.5*g.rms);
            double T=T0*pow(.125/T0,double(z)/(sweeps-1));
            for(int k=0;k<=g.radius;++k)th[k]=probability(exp(-k/T));
            r.perm(order);
            for(int i:order){
                int d=g.field(i,x)*x[i];
                if(d>=0 || (r()>>1)<th[-d]){
                    x[i]=-x[i];score+=d;l.save(score,x);
                }
            }
            l.visits+=g.n;
            observe(static_cast<const Bits&>(x),score,z+1,sweeps);
            if(!l.more())return;
        }
    }
}
// Incremental gain buckets. Tabu tenure, aspiration and perturbation after stalls.
template<class Record=Log>
static void tabu(const Graph& g,Record& l,RNG& rng){
    Bits x=l.history[0].x, gain(g.n), pos(g.n), until(g.n);
    vector<Bits> bucket(2*g.radius+1);
    const int base=max(5,int(sqrt(g.n)));
    int top=0;
    auto insert=[&](int i,int new_gain){
        gain[i]=new_gain;
        auto &b=bucket[g.radius+new_gain];pos[i]=int(b.size());b.push_back(i);
        top=max(top,g.radius+new_gain);
    };
    auto remove=[&](int i){
        auto &b=bucket[g.radius+gain[i]];
        int j=b.back();b[pos[i]]=j;pos[j]=pos[i];b.pop_back();
    };
    int score=l.best;
    for(int i=0;i<g.n;i++)insert(i,g.field(i,x)*x[i]);
    auto flip=[&](int i){
        score+=gain[i];remove(i);insert(i,-gain[i]);
        for(int t=g.off[i];t<g.off[i+1];++t){
            auto [j,w]=g.a[t];
            remove(j);insert(j,gain[j]-2*w*x[i]*x[j]);
        }
        x[i]=-x[i];l.save(score,x);l.visits++;
    };
    int last=0;
    for(int step=0;;++step){
        if((step&63)==0 && !l.more())break;
        if(step-last>max(800,2*g.n)){
            last=step;
            int count=max(5,g.n/8);
            for(int k=0;k<count;++k) flip(rng.pick(g.n));
            fill(until.begin(),until.end(),0);
        }
        while(top>0 && bucket[top].empty())--top;
        int v=-1;
        for(int j=top;j>=0 && v<0;--j){
            auto &b=bucket[j];
            int sz=int(b.size()); if(!sz)continue;
            int k=rng.pick(sz);
            for(int z=0;z<sz;++z){
                int i=b[k];
                if(step>=until[i] || score+gain[i]>l.best){v=i;break;}
                if(++k==sz)k=0;
            }
        }
        if(v<0)v=rng.pick(g.n);
        until[v]=step+base+rng.pick(10);
        if(score+gain[v]>l.best)last=step;
        flip(v);
    }
}

struct alignas(32) Lanes {
    int s[8];
    __m256i load()const{return _mm256_load_si256((const __m256i*)s);}
    void put(__m256i x){_mm256_store_si256((__m256i*)s,x);}
};
static __m256i rol(__m256i x,int a){
    return _mm256_or_si256(_mm256_slli_epi32(x,a),_mm256_srli_epi32(x,32-a));
}
struct ParallelRandom {
    // Eight separate xoshiro128++ streams.
    __m256i a,b,c,d;
    explicit ParallelRandom(RNG& r){
        auto gen=[&]() {Lanes x; for(int& z:x.s)z=int(r());return x.load();};
        a=gen();b=gen();c=gen();d=gen();
    }
    __m256i next(){
        auto out=_mm256_add_epi32(rol(_mm256_add_epi32(a,d),7),a);
        auto t=_mm256_slli_epi32(b,9);
        c=_mm256_xor_si256(c,a);d=_mm256_xor_si256(d,b);
        b=_mm256_xor_si256(b,c);a=_mm256_xor_si256(a,d);
        c=_mm256_xor_si256(c,t);d=rol(d,11);
        return _mm256_srli_epi32(out,1);
    }
};
using State=vector<Lanes>;
static Bits one(const State& x,int k){
    Bits z(x.size());for(int i=0;i<int(z.size());++i)z[i]=x[i].s[k];return z;
}
static int argmax(const Lanes& x){
    int k=0;for(int z=1;z<8;++z)if(x.s[z]>x.s[k])k=z;return k;
}
template<class Observer=NoObserver,class Record=Log>
static void block_search(const Graph& g, Record& l,Record& sampled,RNG& r,int method,Observer observe=Observer()){
    auto blocks=g.blocks();
    Bits order(blocks.size());iota(order.begin(),order.end(),0);
    ParallelRandom rand8(r);
    State x(g.n), chosen(g.n);
    Lanes score,read;
    const auto zero=_mm256_setzero_si256();
    const bool metro=method==6;
    int maxg=g.radius;
    vector<int> prob(2*maxg+1);
    int* lut=prob.data()+maxg;
    double start=max(1.,.5*g.rms);
    // Continuous restart schedule. Lengths are chosen without consulting future checkpoints.
    for(int it=0;l.more();++it){
        int sweeps=min(2048,8<<min(it,8));
        if(method==7)sweeps=64;
        for(int k=0;k<8;k++){
            if(it && k<4 && method!=8){
                auto &s=sampled.history.back().x;
                for(int i=0;i<g.n;++i)x[i].s[k]=s[i];
            }else for(int i=0;i<g.n;++i)x[i].s[k]=r.spin();
            auto a=one(x,k);
            score.s[k]=g.score(a);l.save(score.s[k],a);sampled.save(score.s[k],a);
        }
        for(int z=0;z<sweeps;++z){
            double t=start*pow(.125/start,double(z)/(sweeps-1));
            for(int h=-maxg;h<=maxg;++h)
                lut[h]=probability(metro?exp(min(0.,h/t)):1./(1.+exp(-h/t)));
            r.perm(order);
            for(int c:order){
                auto cur=score.load(), best=cur;
                for(int i:blocks[c]){
                    auto field=zero;
                    for(int p=g.off[i];p<g.off[i+1];p++){
                        const auto [j,w]=g.a[p];
                        auto s=x[j].load();
                        field=_mm256_add_epi32(field,_mm256_mullo_epi32(s,_mm256_set1_epi32(w)));
                    }
                    // Flipping a spin changes the stated signed cut by x_i * sum_j w_ij x_j.
                    auto old=x[i].load();
                    auto gain=_mm256_sign_epi32(field,old);
                    auto p=_mm256_i32gather_epi32(lut,gain,4);
                    auto flip=_mm256_cmpgt_epi32(p,rand8.next());
                    if(metro)flip=_mm256_or_si256(flip,_mm256_cmpgt_epi32(gain,_mm256_set1_epi32(-1)));
                    auto draw=_mm256_sub_epi32(_mm256_xor_si256(old,flip),flip);
                    auto better=_mm256_cmpgt_epi32(gain,zero);
                    auto ties=_mm256_cmpeq_epi32(gain,zero);
                    auto opt=_mm256_or_si256(better,_mm256_and_si256(ties,flip));
                    chosen[i].put(_mm256_sub_epi32(_mm256_xor_si256(old,opt),opt));
                    x[i].put(draw);
                    cur=_mm256_add_epi32(cur,_mm256_and_si256(flip,gain));
                    best=_mm256_add_epi32(best,_mm256_max_epi32(gain,zero));
                }
                l.visits+=8*(long long)blocks[c].size();
                score.put(cur);read.put(best);
                int k=argmax(read);
                if(read.s[k]>l.best){
                    auto y=one(x,k);for(int i:blocks[c])y[i]=chosen[i].s[k];
                    l.save(read.s[k],y);
                }
                k=argmax(score);
                if(score.s[k]>sampled.best)sampled.save(score.s[k],one(x,k));
            }
            observe(static_cast<const State&>(x),static_cast<const Lanes&>(score),z+1,sweeps);
            if(!l.more())return;
        }
    }
}
API int warm_cut(int n,int m,const Edge* e,unsigned seed,int* ret){
    try{
        Graph g(n,m,e);
        Bits x(n),order(n);
        RNG r(seed+0x58dfc4ddef224721ULL);
        iota(order.begin(),order.end(),0);r.perm(order);
        for(int i:order){
            int h=g.field(i,x);
            x[i]=h==0?r.spin():(h<0?1:-1);
        }
        // One improvement sweep, then orient vertex 0 consistently.
        r.perm(order);
        for(int i:order) if(g.field(i,x)*x[i]>0)x[i]=-x[i];
        for(int i=0;i<n;++i)ret[i]=-x[0]*x[i];
        return g.score(x);
    }catch(...){return -2147483647;}
}
static void export_events(const Graph& g,Log& l,double base,double warm_ms,
                      int nt,const double* ms,int* vals,double* times,unsigned char* bits) {
    for(const auto& e:l.history){
        if(g.score(e.x)!=e.score)throw logic_error("drift");
    }
    for(int p=0;p<2;++p){
        int j=0;
        for(int k=0;k<nt;++k){
            double cap=ms[k]-(p?base+warm_ms:0.);
            while(j+1<int(l.history.size()) && l.history[j+1].ms<=cap)++j;
            const auto& event=l.history[j];
            int idx=k+p*nt;
            vals[idx]=event.score;times[idx]=event.ms;
            for(int i=0;i<g.n;++i)bits[idx*g.n+i]=event.x[i]>0;
        }
    }
}
// Returns both solver-only and inclusive-clock snapshots. The common warm solution
// is always available; caller checks that its creation fits all inclusive deadlines.
API int solve_cut(int n,int m,const Edge* edges,const int* init,unsigned seed,int method,
                  int nt,const double* ms,double warm_ms,int* vals,double* times,
                  unsigned char* io,double* stat){
    try{
        auto start=Clock::now();
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Log l(g,warm,ms[nt-1]), sampled(g,warm,ms[nt-1]);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        if(method==1 || method==2)mq_run(g,l,method,seed);
        else{
            l.begin();sampled.start=l.start;
            if(method==3)single(g,l,rng,0);
            else if(method==4)tabu(g,l,rng);
            else if(method>=5 && method<=8)block_search(g,l,sampled,rng,method);
            else throw logic_error("unknown method");
        }
        stat[0]=chrono::duration<double,milli>(l.start-start).count();
        stat[1]=l.now();stat[2]=double(l.visits);stat[3]=double(l.history.size()-1);
        export_events(g,l,stat[0],warm_ms,nt,ms,vals,times,io);
        if(method>=5){
            export_events(g,sampled,stat[0],warm_ms,nt,ms,vals+2*nt,times+2*nt,io+2*nt*n);
        }
        return 0;
    }catch(const logic_error&){return 1;}catch(...){return 2;}
}
