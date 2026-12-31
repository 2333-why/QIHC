// Post hoc replay only. No clock or estimator in the measured binary uses this file.
#include "../scale_cut_v1/native.cpp"

struct ReplayDone {};
struct Replay {
    const Graph& g;
    const Bits& warm;
    RNG mirror;
    Bits order;
    vector<Bits> colors;
    State old,choice;
    Bits restart;
    const Bits& target;
    int value,truth,maximum=0,record,steps=0,sum=0,low;
    long long visits;
    bool found=false;
    int* stats;
    unsigned char* mask;

    int cut(const Bits& b)const{
        int v=0;
        for(int t=0;t<g.m;t++)v+=b[g.e[t].u]!=b[g.e[t].v];
        return v;
    }
    vector<int> raw,weighted;
    int limit;
    Replay(const Graph& g,const Bits& start,const Bits& aim,unsigned seed,
           long long visits,int* stats,unsigned char* masks):
        g(g),warm(start),mirror(0xda3e39cb94b95bdbULL+seed),colors(g.blocks()),
        old(g.n),choice(g.n),target(aim),value(g.score(aim)),truth(cut(aim)),
        maximum(cut(start)),record(g.score(start)),visits(visits),stats(stats),mask(masks),
        raw(8),weighted(8){
        ParallelRandom skip(mirror); // The stream initializer consumes 32 words.
        order.resize(colors.size());iota(order.begin(),order.end(),0);
        low=g.e[0].w;
        for(int t=0;t<g.m;++t)low=min(low,g.e[t].w);
        if(low<=0 || record>value || visits%(8LL*g.n))throw logic_error("input");
        limit=min(g.m,value/low);
        fill(stats,stats+16,0);fill(mask,mask+3*g.n,0);
        if(value==record){
            if(target!=warm)throw logic_error("fallback");
            trivial(0,warm);
        }
    }
    void stop(int reason){
        if(!found)throw logic_error("target never emitted");
        stats[11]=reason;stats[12]=steps;
        // Once a prefix has matched the selected true score, no strict
        // certificate is possible. Keep a simple conservative bound.
        stats[13]=reason==1?limit:maximum;
        stats[14]=maximum;
        if(stats[13]<maximum || stats[13]<stats[8])throw logic_error("bound");
        throw ReplayDone();
    }
    void trivial(int kind,const Bits& b){
        if(target!=b)throw logic_error("initial vector");
        stats[0]=kind;stats[1]=steps;stats[2]=0;stats[3]=-1;
        stats[4]=truth;stats[5]=truth;stats[6]=truth;stats[7]=truth;
        stats[8]=maximum;
        for(int i=0;i<g.n;i++)mask[i]=mask[g.n+i]=(b[i]>0);
        found=true;
        stop(1);
    }
    void init(){
        for(int k=0;k<8;k++){
            for(int i=0;i<g.n;i++)old[i].s[k]=
                (steps>0 && k<4)?restart.at(i):mirror.spin();
            auto b=one(old,k);
            raw[k]=cut(b);weighted[k]=g.score(b);
            if(weighted[k]>value)stop(2);
            maximum=max(maximum,raw[k]);
            record=max(record,weighted[k]);
            if(!found && record==value)trivial(1,b);
            if(found && maximum>=truth)stop(1);
        }
    }
    void at_block(const State& x,int c){
        Lanes read;
        int best[8],ideal[8],next[8],model[8],fixed[8]={0};
        for(int k=0;k<8;k++){
            best[k]=ideal[k]=next[k]=raw[k];
            model[k]=read.s[k]=weighted[k];
        }
        for(int i:colors[c]){
            int h[8]={0},hw[8]={0};
            for(int p=g.off[i];p<g.off[i+1];++p){
                auto [j,w]=g.a[p];
                for(int k=0;k<8;k++){h[k]+=old[j].s[k];hw[k]+=w*old[j].s[k];}
            }
            for(int k=0;k<8;k++){
                int a=old[i].s[k],b=x[i].s[k];
                int gain=h[k]*a,delta=hw[k]*a;
                // In the original unit-weight objective, a prefix can realize
                // exactly the improving changes among the bits that moved.
                ideal[k]+=max(0,gain);
                if(a!=b){
                    best[k]+=max(0,gain);
                    next[k]+=gain;
                    model[k]+=delta;
                }else if(gain>0)fixed[k]++;
                choice[i].s[k]=delta>0?-a:delta<0?a:b;
                read.s[k]+=max(0,delta);
            }
        }
        int k=argmax(read);
        if(read.s[k]>value)stop(2); // The next strict improvement must be late.
        maximum=max(maximum,*max_element(best,best+8));
        record=max(record,read.s[k]);
        if(!found && record==value){
            auto y=one(old,k);
            for(int i=0;i<g.n;i++)mask[i]=mask[g.n+i]=(y[i]>0);
            for(int i:colors[c]){
                mask[g.n+i]=x[i].s[k]>0;mask[2*g.n+i]=1;
                y[i]=choice[i].s[k];
            }
            if(y!=target)throw logic_error("returned state");
            stats[0]=2;stats[1]=steps+1;stats[2]=int(colors[c].size());stats[3]=k;
            stats[4]=raw[k];stats[5]=next[k];stats[6]=best[k];stats[7]=ideal[k];
            stats[8]=maximum;stats[9]=fixed[k];stats[10]=sum+1;stats[15]=c;
            found=true;
        }
        ++sum;
        if(found && maximum>=truth)stop(1);
        for(int i:colors[c])old[i]=x[i];
        copy(next,next+8,raw.begin());copy(model,model+8,weighted.begin());
    }
    void observe(const State& x,const Lanes& s,const Log& log,const Log& sample,
                 const RNG& used,int z,int length){
        if(z==1)init();
        mirror.perm(order);
        if(used.x!=mirror.x)throw logic_error("sweep RNG");
        for(int c:order)at_block(x,c);
        for(int k=0;k<8;k++)if(s.s[k]!=weighted[k])throw logic_error("sweep score");
        if(record!=log.best)throw logic_error("record");
        if(z==length)restart=sample.history.back().x;
        ++steps;
        if(log.visits>=visits)stop(3);
    }
};
API int replay_cut(int n,int m,const Edge* edges,const int* init,unsigned seed,
                   const int* goal,long long visits,int* stat,unsigned char* masks){
    try{
        Graph g(n,m,edges);
        Bits warm(init,init+n),y(goal,goal+n);
        Log l(g,warm,600000.),sample(g,warm,600000.);
        RNG r(0xda3e39cb94b95bdbULL+seed);
        Replay witness(g,warm,y,seed,visits,stat,masks);
        l.begin();sample.start=l.start;
        block_search(g,l,sample,r,5,[&](const State& x,const Lanes& s,int z,int length){
            witness.observe(x,s,l,sample,r,z,length);
        });
        return 1;
    }catch(const ReplayDone&){return 0;}catch(...){return 2;}
}
