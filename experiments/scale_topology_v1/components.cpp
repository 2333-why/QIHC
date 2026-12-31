// E005-1.140. Read-only conditional completion on a pair of cuts.
#include "../scale_pool_v1/pool.cpp"
#include "../scale_matched_v1/window.h"

static bool checkpoint(int z,int length) {
    return z==length || (2*z>=length && z%64==0);
}

// A common schedule for all observers. One-sided and two-sided completion
// charge the same inputs at the same sweep numbers. No observer owns an RNG.
template<class Inspector=NoObserver>
static void coupled(const Graph& g,Window& base,Window& sample,Log& archive,
                    RNG& r,int code, double* stat,Inspector inspect=Inspector()){
    if(code<1 || code>5)throw logic_error("control");
    // 1 fixed side, 2 both sides, 3 matched Metropolis, 4 scalar annealing,
    // 5 two greedy passes. Record::bank is called only on selected sweeps.
    int mode=code==1?1:code==5?5:3;
    Record rec(g,base,archive,mode);
    if(code==4){
        single(g,base,r,0,[&](const Bits& x,int score,int z,int len) {
            if(checkpoint(z,len))rec.solo(x,score,len,len);
            inspect(x,score,z,len);
        });
    }else{
        block_search(g,base,sample,r,code==3?6:5,[&](const State& x,const Lanes& score,int z,int len) {
            if(checkpoint(z,len))rec.bank(x,score,len,len);
            inspect(x,score,z,len);
        });
    }
    stat[4]=double(rec.checkpoints);
    stat[5]=double(rec.merges);
    stat[6]=double(rec.joint_wins);
}

API int paired_cut(int n,int m,const Edge* edges,const int* init,unsigned seed,int code,
                   int nt,const double* ms,double warm_ms,int* vals,double* times,
                   unsigned char* io,double* stat){
    try{
        auto start=Clock::now();
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Window base(g,warm,ms[nt-1]),sample(g,warm,ms[nt-1]);
        Log archive(g,warm,ms[nt-1]);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        base.begin();sample.start=archive.start=base.start;
        stat[0]=chrono::duration<double,milli>(base.start-start).count();
        base.grid.set(nt,ms,stat[0]+warm_ms);
        sample.grid.set(nt,ms,stat[0]+warm_ms);
        coupled(g,base,sample,archive,rng,code,stat);
        stat[1]=base.now();stat[2]=double(base.visits);stat[3]=double(base.grid.updates);
        export_events(g,base,stat[0],warm_ms,nt,ms,vals,times,io);
        export_events(g,archive,stat[0],warm_ms,nt,ms,vals+2*nt,times+2*nt,io+2*nt*n);
        return 0;
    }catch(const logic_error&){return 1;}catch(...){return 2;}
}

// This fixture ignores wall time and captures every lane after every sweep.
struct Capture {
    int n,done,cap,*out;
    void operator()(const State& x,const Lanes&,int,int) {
        for(int i=0;i<n;i++)for(int k=0;k<8;k++)out[(done*n+i)*8+k]=x[i].s[k];
        if(++done==cap)throw Finished();
    }
    void operator()(const Bits& x,int,int,int) {
        copy(x.begin(),x.end(),out+done*n);
        if(++done==cap)throw Finished();
    }
};
API int audit_chain(int n,int m,const Edge* edges,const int* init,unsigned seed,
                    int code,int sweeps,int* output){
    try{
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Window base(g,warm,60000.),sample(g,warm,60000.);
        Log archive(g,warm,60000.);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        base.begin();sample.start=archive.start=base.start;
        double stats[7]={0};
        coupled(g,base,sample,archive,rng,code,stats,Capture{n,0,sweeps,output});
        return 1;
    }catch(const Finished&){return 0;}catch(...){return 2;}
}
