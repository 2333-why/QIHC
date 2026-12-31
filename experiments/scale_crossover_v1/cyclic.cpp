#include <functional>
// E005-1.142. Same sweep schedule and same operator on cyclic single-site paths.
// The best prefix is stored in PackedLog. Decode it only on a charged merge.
struct CyclicBank {
    Record& record;
    Bits current;
    explicit CyclicBank(Record& r):record(r),current(r.g.n){}
    void operator()(const State& x,const Lanes& score,const PackedLog& p,int z,int len){
        if(!checkpoint(z,len) || !record.base.more())return;
        ++record.checkpoints;
        for(int i=0;i<record.g.n;i++)current[i]=p.restart(i);
        record.submit(current,p.w.best);
        for(int k=0;k<8 && record.base.more();++k)record.submit(one(x,k),score.s[k]);
    }
};

API int cyclic_join(int n,int m,const Edge* edges,const int* init,unsigned seed,int code,
                    int nt,const double* ms,double warm_ms,int* vals,double* times,
                    unsigned char* io,double* stat){
    try{
        if(code!=11 && code!=12)return 3;
        auto start=Clock::now();
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Window base(g,warm,ms[nt-1]);
        Log archive(g,warm,ms[nt-1]);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        PackedLog p(base);
        base.begin(); archive.start=base.start;
        stat[0]=chrono::duration<double,milli>(base.start-start).count();
        base.grid.set(nt,ms,stat[0]+warm_ms);
        Record rec(g,base,archive,3);
        CyclicBank bank(rec);
        combined_sites(g,p,rng,code,std::ref(bank));
        stat[1]=base.now(); stat[2]=double(base.visits); stat[3]=double(base.grid.updates);
        stat[4]=double(rec.checkpoints); stat[5]=double(rec.merges); stat[6]=double(rec.joint_wins);
        p.finish();
        export_events(g,base,stat[0],warm_ms,nt,ms,vals,times,io);
        export_events(g,archive,stat[0],warm_ms,nt,ms,vals+2*nt,times+2*nt,io+2*nt*n);
        return 0;
    }catch(const logic_error&){return 1;}catch(...){return 2;}
}

// Compare full trajectories and every prefix incumbent at sweep boundaries.
// The original hook sees all individual sites. The derived hook sees sweeps.
struct CountedStop{};
API int fixed_length(int n,int m,const Edge* edges,const int* init,unsigned seed,int code,
                     int sweeps,int* result){
    try{
        if(code!=11 && code!=12)return 3;
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        int original=0;
        for(int step=0;step<2;step++){
            Window base(g,warm,60000.);
            Log archive(g,warm,60000.);
            PackedLog p(base);
            Record rec(g,base,archive,3);
            CyclicBank bank(rec);
            double limit=60000.;
            base.grid.set(1,&limit,0.);
            base.begin();archive.start=base.start;
            RNG rng(0xda3e39cb94b95bdbULL+seed);
            int done=0, idx=0;
            auto keep=[&](int a){
                if(step==0)result[idx]=a;
                else if(result[idx]!=a)throw logic_error("changed state");
                ++idx;
            };
            auto point=[&](const State& x,const Lanes& score,const PackedLog& book){
                for(int i=0;i<n;++i)for(int k=0;k<8;++k)keep(x[i].s[k]);
                for(int k=0;k<8;++k)keep(score.s[k]);
                for(int i=0;i<n;++i)keep(book.restart(i));
                keep(book.w.best);
                if(++done==sweeps)throw CountedStop();
            };
            try{
                if(step==0){
                    sites(g,p,rng,code,[&](const State& x,const Lanes& score,const PackedLog& book,int i,int){
                        if(i==n-1)point(x,score,book);
                    });
                }else{
                    combined_sites(g,p,rng,code,[&](const State& x,const Lanes& score,const PackedLog& book,int z,int len){
                        bank(x,score,book,z,len);
                        if(g.score(bank.current)!=book.w.best && checkpoint(z,len))
                            throw logic_error("packed record");
                        point(x,score,book);
                    });
                }
            }catch(const CountedStop&){}
            if(done!=sweeps || idx!=sweeps*(9*n+9))return 4;
            if(!step)original=idx;
            else if(idx!=original || rec.merges!=9*rec.checkpoints || !rec.merges)return 5;
            for(const auto& ev:archive.history)if(g.score(ev.x)!=ev.score)return 6;
        }
        return 0;
    }catch(const logic_error&){return 1;}catch(...){return 2;}
}
