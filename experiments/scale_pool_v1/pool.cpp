// Reuse the exact heat-bath, Metropolis, and simulated-annealing transitions.
// Only this translation unit attaches a read-only sweep observer.
#include "../scale_cut_v1/native.cpp"

// Vertices connected by edges with identical cut status share one flip bit.
// The quotient is bipartite, even for frustrated signed input.
struct Join {
    const Graph &g;
    Bits parent,side,delta,flip;
    explicit Join(const Graph &a):g(a),parent(a.n),side(a.n),delta(a.n),flip(a.n){}
    int root(int i) {
        int j=i;
        while(parent[j]>=0)j=parent[j];
        while(i!=j){
            int k=parent[i];parent[i]=j;i=k;
        }
        return j;
    }
    void link(int i,int j){
        int p=root(i), q=root(j);
        if(p==q)return;
        if(parent[p]>parent[q])swap(p,q);
        parent[p]+=parent[q];parent[q]=p;
    }
    // mode 1: one-sided partition crossover. 2: choose orientation.
    // mode 3: conditionally complete the opposite color on the new boundary.
    int merge(const Bits& x,const Bits& y,Bits& out,int mode){
        fill(parent.begin(),parent.end(),-1);
        for(int i=0;i<g.n;i++)side[i]=x[i]!=y[i];
        for(int t=0;t<g.m;t++){
            auto [i,j,w]=g.e[t];
            if(side[i]==side[j])link(i,j);
        }
        // Flatten without writing parent[root]=root until all finds have finished.
        for(int i=0;i<g.n;i++)root(i);
        for(int i=0;i<g.n;i++)if(parent[i]<0)parent[i]=i;
        fill(delta.begin(),delta.end(),0);
        for(int t=0;t<g.m;t++){
            auto [i,j,w]=g.e[t];
            if(side[i]==side[j])continue;
            int gain=w*x[i]*x[j];
            delta[parent[i]]+=gain;
            delta[parent[j]]+=gain;
        }
        int gain[2]={0,0};
        for(int i=0;i<g.n;i++)gain[side[i]]+=max(0,delta[i]);
        int first=(mode==1 || gain[1]>=gain[0]);
        int extra=gain[first];
        for(int i=0;i<g.n;i++)flip[i]=int(side[i]==first && delta[i]>0);
        if(mode==3){
            for(int t=0;t<g.m;t++){
                auto [i,j,w]=g.e[t];
                if(side[i]==side[j])continue;
                int u=parent[i],v=parent[j];
                if(side[u]!=first)swap(u,v);
                if(flip[u])delta[v]-=2*w*x[i]*x[j];
            }
            for(int i=0;i<g.n;i++)if(side[i]!=first && delta[i]>0){
                extra+=delta[i];flip[i]=1;
            }
        }
        for(int i=0;i<g.n;i++)out[i]=flip[parent[i]]?-x[i]:x[i];
        return extra;
    }
};

API int try_pair(int n,int m,const Edge* e,const int* x,const int* y,int mode,int* out){
    try{
        Graph g(n,m,e);
        Join op(g);
        Bits a(x,x+n),b(y,y+n),c(n);
        int val=op.merge(a,b,c,mode);
        copy(c.begin(),c.end(),out);
        return val;
    }catch(...){return (-2147483647-1);}
}

struct Record {
    const Graph& g;
    Log& base;
    Log& archive;
    int mode;
    Join op;
    Bits trial;
    long long checkpoints=0,merges=0,joint_wins=0;
    Record(const Graph& a,Log& b, Log& c,int method):
        g(a),base(b),archive(c),mode(method),op(a),trial(g.n){}
    bool eligible(int z,int length)const{
        return z==length || (mode>=4 && 2*z>=length && z%64==0);
    }
    void submit(const Bits& x,int score){
        int v=0;
        if(mode==5){
            trial=x;
            v=score;
            for(int j=0;j<2;j++)for(int i=0;i<g.n;i++){
                int d=trial[i]*g.field(i,trial);
                if(d>0){v+=d;trial[i]=-trial[i];}
            }
        }else{
            const auto &old=archive.history.back();
            v=old.score+op.merge(old.x,x,trial,min(mode,3));
            if(v<score || v<old.score)throw logic_error("parent bound");
        }
        ++merges;
        joint_wins+=int(v>max(archive.best,score));
        archive.save(v,trial);
    }
    bool trigger(int z,int length){
        if(!eligible(z,length) || !base.more())return false;
        ++checkpoints;
        auto &best=base.history.back();
        submit(best.x,best.score);
        return true;
    }
    void bank(const State& x,const Lanes& score,int z,int length){
        if(!trigger(z,length))return;
        for(int k=0;k<8 && base.more();k++) submit(one(x,k),score.s[k]);
    }
    void solo(const Bits& x,int score,int z,int length){
        if(trigger(z,length) && base.more())submit(x,score);
    }
};

// Keep base and recombined histories separately. The admissible incumbent at a
// deadline is the better of the two histories at that same deadline.
API int pool_cut(int n,int m,const Edge* edges,const int* init,unsigned seed,int method,
                  int nt,const double* ms,double warm_ms,int* vals,double* times,
                  unsigned char* io,double* stat){
    try{
        auto start=Clock::now();
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Log base(g,warm,ms[nt-1]),sample(g,warm,ms[nt-1]),archive(g,warm,ms[nt-1]);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        if(method<1 || method>7)throw logic_error("mode");
        base.begin();sample.start=archive.start=base.start;
        Record rec(g,base,archive,method>5?4:method);
        if(method==7){
            single(g,base,rng,0,[&](const Bits& x,int score,int z,int length){
                rec.solo(x,score,z,length);
            });
        }else{
            block_search(g,base,sample,rng,method==6?6:5,
                         [&](const State& x,const Lanes& score,int z,int length){
                             rec.bank(x,score,z,length);
                         });
        }
        stat[0]=chrono::duration<double,milli>(base.start-start).count();
        stat[1]=base.now();stat[2]=double(base.visits);stat[3]=double(archive.history.size()-1);
        stat[4]=double(rec.checkpoints);stat[5]=double(rec.merges);stat[6]=double(rec.joint_wins);
        for(int i=0;i<3;i++){
            auto &log=(i==0?archive:i==1 && method!=7?sample:base);
            int k=2*i*nt;
            export_events(g,log,stat[0],warm_ms,nt,ms,vals+k,times+k,io+(long long)k*n);
        }
        return 0;
    }catch(const logic_error&){return 1;}catch(...){return 2;}
}

// Small regression fixture only. Observe equal-length trajectories without
// allowing differences in CPU speed to change their length.
struct Finished {};
API int trajectory(int n,int m,const Edge* edges,const int* init,unsigned seed,int method,
                   int sweeps,int* output){
    try{
        Graph g(n,m,edges);
        Bits warm(init,init+n);
        Log base(g,warm,60000.),sample(g,warm,60000.),archive(g,warm,60000.);
        RNG rng(0xda3e39cb94b95bdbULL+seed);
        base.begin();sample.start=archive.start=base.start;
        bool active=method>0;
        int arm=abs(method);
        Record rec(g,base,archive,arm>5?4:arm);
        int done=0;
        if(arm==7){
            single(g,base,rng,0,[&](const Bits& x,int score,int z,int length){
                copy(x.begin(),x.end(),output+done*n);
                if(active)rec.solo(x,score,z,length);
                if(++done==sweeps)throw Finished();
            });
        }else{
            block_search(g,base,sample,rng,arm==6?6:5,
                         [&](const State& x,const Lanes& score,int z,int length){
                             for(int i=0;i<n;i++)for(int k=0;k<8;k++)
                                  output[8*(done*n+i)+k]=x[i].s[k];
                             if(active)rec.bank(x,score,z,length);
                             if(++done==sweeps)throw Finished();
                         });
        }
        return 1;
    }catch(const Finished&){return 0;}catch(...){return 2;}
}
