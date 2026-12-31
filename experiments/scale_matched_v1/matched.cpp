// E005-1.139. Use the same compiler and kernels for all native comparisons.
#include "../scale_cut_v1/native.cpp"

// In each interval between consecutive observation times, only the last
// improvement can be visible at a deadline. The initial fallback stays at [0].
struct Intervals {
    vector<double> limits;
    size_t index=0;
    int updates=0;
    void set(int nt,const double* ms,double offset) {
        for(int i=0;i<nt;i++){
            limits.push_back(ms[i]);
            limits.push_back(ms[i]-offset);
        }
        sort(limits.begin(),limits.end());
    }
    bool append(double time) {
        auto prev=index;
        while(index<limits.size() && time>limits[index])++index;
        return ++updates==1 || prev!=index;
    }
};
struct Window: Log {
    using Log::Log;
    Intervals grid;
    void save(int v,const Bits& x){
        if(v<=best)return;
        best=v;
        auto t=now();
        if(grid.append(t))history.push_back({t,v,x});
        else{
            auto &z=history.back();
            z.ms=t;z.score=v;z.x=x;
        }
    }
};

// Each negative spin contributes one bit in its row. On a strict improvement
// the winning lane and the packed rows identify the entire candidate. Every
// single-site prefix is eligible, not just the last state of each sweep.
using Rows=vector<unsigned char>;
static unsigned char signs(const Lanes& x) {
    return (unsigned char)_mm256_movemask_ps(_mm256_castsi256_ps(x.load()));
}
struct Packed {
    Rows rows;
    int lane,score;
    double ms;
    int spin(int j)const{return 1-2*((rows[j]>>lane)&1);}
};
struct PackedLog {
    Window& w;
    vector<Packed> events;
    explicit PackedLog(Window& w):w(w){}
    int restart(int i)const{
        return events.empty()?w.history[0].x[i]:events.back().spin(i);
    }
    void update(const Lanes& score,const Rows& x) {
        int k=argmax(score);
        int v=score.s[k];
        if(v<=w.best)return;
        double t=w.now();
        w.best=v;
        if(w.grid.append(t))events.push_back({x,k,v,t});
        else{
            auto &e=events.back();e.lane=k;e.score=v;e.ms=t;e.rows=x;
        }
    }
    void finish(){
        for(const auto& e:events) {
            Bits x(w.n);
            for(int i=0;i<w.n;++i)x[i]=e.spin(i);
            w.history.push_back({e.ms,e.score,move(x)});
        }
    }
};
template<class Observer=NoObserver>
static void sites(const Graph& g,PackedLog& p,RNG& r,int method,Observer check=Observer()){
    // Method 9/10 uses shuffled sweeps, 11/12 cyclic sweeps.
    // Same random streams, lane count, restart rule and temperature as block_search.
    const bool metro=method%2==0;
    ParallelRandom rand8(r);
    State x(g.n);
    Rows rows(g.n);
    Lanes score;
    Bits order(g.n);
    iota(order.begin(),order.end(),0);
    vector<int> prob(2*g.radius+1);
    int* lut=prob.data()+g.radius;
    const double start=max(1.,.5*g.rms);
    auto& l=p.w;
    for(int it=0;l.more();++it){
        const int sweeps=min(2048,8<<min(it,8));
        for(int k=0;k<8;k++){
            for(int i=0;i<g.n;++i)x[i].s[k]=(it && k<4)?p.restart(i):r.spin();
            score.s[k]=g.score(one(x,k));
        }
        for(int i=0;i<g.n;++i)rows[i]=signs(x[i]);
        p.update(score,rows);
        check(x,score,p,-1,-1);
        for(int z=0;z<sweeps;++z){
            const double t=start*pow(.125/start,double(z)/(sweeps-1));
            for(int h=-g.radius;h<=g.radius;++h)
                lut[h]=probability(metro?exp(min(0.,h/t)):1./(1.+exp(-h/t)));
            if(method<=10)r.perm(order);
            auto cur=score.load();
            auto high=_mm256_set1_epi32(l.best);
            for(int i:order){
                auto field=_mm256_setzero_si256();
                for(int a=g.off[i];a<g.off[i+1];++a){
                    auto [j,w]=g.a[a];
                    field=_mm256_add_epi32(field,_mm256_mullo_epi32(x[j].load(),_mm256_set1_epi32(w)));
                }
                auto old=x[i].load();
                auto gain=_mm256_sign_epi32(field,old);
                auto th=_mm256_i32gather_epi32(lut,gain,4);
                auto flip=_mm256_cmpgt_epi32(th,rand8.next());
                if(metro)flip=_mm256_or_si256(flip,_mm256_cmpgt_epi32(gain,_mm256_set1_epi32(-1)));
                x[i].put(_mm256_sub_epi32(_mm256_xor_si256(old,flip),flip));
                rows[i]=signs(x[i]);
                cur=_mm256_add_epi32(cur,_mm256_and_si256(flip,gain));
                score.put(cur);
                auto improve=_mm256_cmpgt_epi32(cur,high);
                if(!_mm256_testz_si256(improve,improve)){
                    p.update(score,rows);
                    high=_mm256_set1_epi32(l.best);
                }
                check(x,score,p,i,z);
            }
            l.visits+=8LL*g.n;
            if(!l.more())return;
        }
    }
}

API int matched_cut(int n,int m,const Edge* edges,const int* init,unsigned seed,int method,
                  int nt,const double* ms,double warm_ms,int* vals,double* times,
                  unsigned char* io,double* stat){
    try{
        auto start=Clock::now();
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Window l(g,warm,ms[nt-1]),sample(g,warm,ms[nt-1]);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        PackedLog p(l);
        l.begin();sample.start=l.start;
        stat[0]=chrono::duration<double,milli>(l.start-start).count();
        l.grid.set(nt,ms,stat[0]+warm_ms);
        sample.grid.set(nt,ms,stat[0]+warm_ms);
        if(method==3)single(g,l,rng,0);
        else if(method==4)tabu(g,l,rng);
        else if(method==5 || method==6)block_search(g,l,sample,rng,method);
        else if(method>=9 && method<=12)sites(g,p,rng,method);
        else throw logic_error("method");
        stat[1]=l.now();stat[2]=double(l.visits);stat[3]=double(l.grid.updates);
        p.finish();
        export_events(g,l,stat[0],warm_ms,nt,ms,vals,times,io);
        if(method==5 || method==6)
            export_events(g,sample,stat[0],warm_ms,nt,ms,vals+2*nt,times+2*nt,io+2*nt*n);
        return 0;
    }catch(const logic_error&){return 1;}catch(...){return 2;}
}

// Toy tests only. Re-evaluate all eight states after every single-site update
// and compare the packed incumbent to a separate full-history record.
struct StopCheck {};
API int test_sites(int n,int m,const Edge* edges,const int* init,unsigned seed,int method,int steps){
    try{
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Window l(g,warm,60000.);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        PackedLog p(l);
        int best=l.best, count=0;
        Bits y=warm;
        const double limits[]={.01,.5,2.,4.,60000.};
        l.grid.set(5,limits,.004);
        l.begin();
        sites(g,p,rng,method,[&](const State& x,const Lanes& s,const PackedLog& rec,int i,int z){
            for(int k=0;k<8;k++){
                auto v=one(x,k);
                int score=g.score(v);
                if(s.s[k]!=score)throw logic_error("single-site drift");
                if(score>best){best=score;y=v;}
            }
            if(rec.w.best!=best)throw logic_error("maximum");
            for(int j=0;j<n;j++)if(rec.restart(j)!=y[j])throw logic_error("packing");
            if(i>=0 && ++count==steps)throw StopCheck();
        });
        return 1;
    }catch(const StopCheck&){return 0;}catch(...){return 2;}
}
API int test_intervals(){
    double caps[]={10,20,40};
    Intervals grid;
    grid.set(3,caps,3.);
    vector<double> recorded;
    vector<double> all={1.,7.,7.1,9.,10.,10.1,17.,20.,21.,36.,37.,38.,39.,40.,41.};
    for(double t:all) {
        if(grid.append(t))recorded.push_back(t);
        else recorded.back()=t;
    }
    if(recorded.size()!=7)return 1;
    for(double t:grid.limits)
        if(*prev(upper_bound(all.begin(),all.end(),t))!=*prev(upper_bound(recorded.begin(),recorded.end(),t)))return 2;
    return 0;
}
