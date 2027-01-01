// Conditional completion on a signed graph. The baseline loops are included unchanged.
#include "../scale_matched_v1/matched.cpp"

namespace profile {
inline void require(bool cond) { if (!cond) throw logic_error("profile invariant"); }
struct Step {
    int i, count;
    Pair child[3];
    int value(int mask) const {
        int up=0, down=0;
        for(int j=0;j<count;++j)
            ((mask>>j)&1 ? down : up) += child[j].w;
        return max(up,down);
    }
    int best(const Bits& spins) const {
        int field=0;
        for(int j=0;j<count;++j)
            field+=child[j].w*spins[child[j].j];
        return field>0 ? -1 : 1;
    }
};

struct Kernel {
    int n,offset=0,scale=2;
    vector<Edge> edges;
    vector<Step> step;
    Bits index;
    int counts[4]={};
    int odd=0;
    explicit Kernel(int n):n(n){}
    void build(const Graph& g,int width,bool verify){
        require(g.n==n && width>=0 && width<=3 && step.empty() && edges.empty());
        vector<vector<Pair>> adj(n);
        vector<unsigned char> active(n,1),queued(n,0);
        vector<int> work[2];
        auto schedule=[&](int i){
            int d=(int)adj[i].size();
            if(active[i] && d<=width && !queued[i]){
                queued[i]=1;
                work[d==3].push_back(i);
            }
        };
        for(int i=0;i<n;++i){
            adj[i].reserve(g.off[i+1]-g.off[i]+1);
            for(int t=g.off[i];t<g.off[i+1];++t)
                adj[i].push_back({g.a[t].j,2*g.a[t].w});
            schedule(i);
        }
        step.reserve(n);
        auto add=[&](int i,int j,int weight,bool must_exist){
            if(!weight)return;
            auto &v=adj[i];
            for(auto& e:v) if(e.j==j){
                e.w+=weight;
                if(!e.w){e=v.back();v.pop_back();}
                else require(!must_exist);
                return;
            }
            require(!must_exist);
            v.push_back({j,weight});
        };
        while(!work[0].empty() || !work[1].empty()){
            auto &q=work[work[0].empty()];
            int i=q.back(); q.pop_back(); queued[i]=0;
            int d=(int)adj[i].size();
            require(active[i]);
            if(d>width)continue;
            Step s{};
            s.i=i;s.count=d;
            int wsum=0;
            for(int j=0;j<d;++j){
                Pair a=adj[i][j];
                s.child[j]=a; wsum+=a.w;
                add(a.j,i,-a.w,true);
            }
            require(wsum%2==0);
            int base=s.value(0);
            offset+=base;
            int delta[3]={};
            for(int j=0;j<d;++j)delta[j]=s.value(1<<j)-base;
            int new_w[3][3]={};
            for(int a=0;a<d;++a)for(int b=a+1;b<d;++b){
                int twice=delta[a]+delta[b]-(d==3 ? delta[3-a-b]:0);
                require(twice%2==0);
                int w=twice/2;
                if(w%2!=0)++odd;
                int u=s.child[a].j,v=s.child[b].j;
                add(u,v,w,false); add(v,u,w,false);
                new_w[a][b]=w;
            }
            if(verify){
                for(int mask=0;mask<(1<<d);++mask){
                    int value=base;
                    for(int a=0;a<d;++a)for(int b=a+1;b<d;++b)
                        if(((mask>>a)^(mask>>b))&1)value+=new_w[a][b];
                    require(s.value(mask)==value);
                }
            }
            step.push_back(s);++counts[d];active[i]=0;
            for(int j=0;j<d;++j)schedule(s.child[j].j);
        }
        Bits rank(n,-1);
        for(int i=0;i<n;++i)if(active[i]){
            rank[i]=(int)index.size();index.push_back(i);
        }
        bool even=true;
        for(int i:index){
            int total=0;
            require(int(adj[i].size())>width);
            for(auto [j,w]:adj[i]){
                require(w!=0 && rank[j]>=0 && j!=i);
                total+=w;
                if(j>i)edges.push_back({rank[i],rank[j],w});
                if(w%2!=0)even=false;
            }
            require(total%2==0);
        }
        if(even)for(auto& e:edges)e.w/=2;
        else scale=1;
        require(step.size()+index.size()==size_t(n));
        require(edges.size()<=size_t(g.m));
    }
    Bits restrict_to(const Bits& original) const {
        Bits core(index.size());
        for(int i=0;i<(int)index.size();++i)core[i]=original[index[i]];
        return core;
    }
    Bits expand(const Bits& core) const {
        require(core.size()==index.size());
        Bits out(n);
        for(int i=0;i<int(core.size());++i)out[index[i]]=core[i];
        for(auto k=step.rbegin();k!=step.rend();++k)out[k->i]=k->best(out);
        return out;
    }
    int value(int score) const {
        const int v=score*scale+offset;
        require(v%2==0);
        return v/2;
    }
};
}  // namespace profile

// Test-only interface. Allow arbitrary assignments of every surviving vertex.
API int audit_profile(int n,int m,const Edge* e,int cap,const int* x,
                      int* out,int* indices,Edge* links,int* meta){
    using namespace profile;
    try{
        Graph g(n,m,e);
        Kernel k(n);k.build(g,cap,true);
        Bits v(x,x+n);
        Bits y=k.expand(k.restrict_to(v));
        copy(y.begin(),y.end(),out);
        copy(k.index.begin(),k.index.end(),indices);
        copy(k.edges.begin(),k.edges.end(),links);
        meta[0]=(int)k.index.size();meta[1]=(int)k.edges.size();
        meta[2]=k.offset;meta[3]=k.scale;meta[4]=g.score(y);meta[5]=k.odd;
        for(int j=0;j<4;++j)meta[6+j]=k.counts[j];
        return 0;
    }catch(...){return 1;}
}

// A strict wall-clock run. A candidate becomes available only after the
// complete n-bit assignment has been reconstructed and copied to the caller.
API int profile_cut(int n,int m,const Edge* e,int cap,int method,unsigned seed,
                    double budget,unsigned char* out,double* info){
    using namespace profile;
    try{
        auto clock=Clock::now();
        require((cap==0 || cap==2 || cap==3) && (method==5 || method==12));
        for(int i=0;i<24;++i)info[i]=0.;
        fill(out,out+n,(unsigned char)0);
        int best=0;
        double last=0.;
        auto publish=[&](const Bits& v,int value){
            if(value<=best)return;
            // Keep a backup of the incumbent in case the copy misses the deadline.
            vector<unsigned char> saved(out,out+n);
            for(int i=0;i<n;++i)out[i]=(unsigned char)(v[i]>0);
            double t=millis(clock);
            if(t<=budget){best=value;last=t;}
            else{copy(saved.begin(),saved.end(),out); ++info[17];}
        };
        Bits warm(n);
        int gv=warm_cut(n,m,e,seed,warm.data());
        require(gv>=0);
        info[0]=gv;publish(warm,gv);info[1]=millis(clock);
        Kernel k(n);
        Bits start;
        const Edge* a=e;
        int cn=n,cm=m;
        if(cap){
            Graph original(n,m,e);
            // Check the local identities on all possible boundaries, on the clock.
            k.build(original,cap,true);
            start=k.restrict_to(warm);
            a=k.edges.data();cn=int(k.index.size());cm=int(k.edges.size());
        }else start=warm;
        info[2]=millis(clock);
        info[3]=cn;info[4]=cm;info[5]=k.offset;info[6]=k.scale;
        for(int j=0;j<4;++j)info[7+j]=k.counts[j];
        info[11]=k.odd;
        auto value=[&](int z){return cap?k.value(z):z;};
        auto emit=[&](const Bits& v,int z){
            int full=value(z);
            if(full>best){
                if(cap)publish(k.expand(v),full);
                else publish(v,full);
            }
        };
        double guard=.8+.00009*n;
        info[12]=guard;
        if(!cn){
            require(!cm && cap);
            emit(start,0);
            info[13]=best;
            info[14]=millis(clock);
        }else{
            Graph g(cn,cm,a);
            int startscore=g.score(start);
            require(value(startscore)>=gv);
            emit(start,startscore);
            info[13]=best;
            Window l(g,start,budget),sample(g,start,budget);
            PackedLog p(l);
            RNG r(0xda3e39cb94b95bdbULL+seed);
            info[14]=millis(clock);
            if(info[14]+guard<budget){
                // Both solver loops have identical time checks and restart policy
                // to the original eight-lane implementations.
                l.start=clock;sample.start=clock;
                l.budget=budget-guard;sample.budget=budget-guard;
                l.grid.set(1,&l.budget,0.);sample.grid.set(1,&l.budget,0.);
                if(method==5)block_search(g,l,sample,r,5);
                else {sites(g,p,r,12);p.finish();}
                info[15]=double(l.visits);
                info[16]=millis(clock);
                for(auto it=l.history.rbegin();it!=l.history.rend();++it){
                    if(it->ms<=l.budget){
                        emit(it->x,it->score);
                        break;
                    }
                }
            }
        }
        info[18]=millis(clock);info[19]=last;info[20]=best;
        // Check the exported decision outside the clock. No decision can change here.
        int actual=0;
        for(int t=0;t<m;++t)if(out[e[t].u]!=out[e[t].v])actual+=e[t].w;
        require(actual==best);
        return 0;
    }catch(const logic_error&){return 1;}catch(...){return 2;}
}
