// Included after the pinned reference functions. No state or score from a different run.
namespace direction {
using profile::require;
struct Unit {int i,j,w;};
struct Grouped {
    vector<vector<Unit>> blocks;
    Bits order;
    int paired=0;
    void build(const Graph& g) {
        // Greedily match to an unused neighbor with largest w^2/(D_i D_j).
        Bits mass(g.n,0), owner(g.n,-1), seen(g.n+1,-1);
        for(int i=0;i<g.n;++i)
            for(int p=g.off[i];p<g.off[i+1];++p) mass[i]+=abs(g.a[p].w);
        for(int i=0;i<g.n;++i){
            if(owner[i]>=0)continue;
            int j=-1, w=0;
            for(int p=g.off[i];p<g.off[i+1];++p){
                auto e=g.a[p]; if(owner[e.j]>=0)continue;
                if(j<0 || 1LL*e.w*e.w*mass[j]>1LL*w*w*mass[e.j]){
                    j=e.j;w=e.w;
                }
            }
            for(int v:{i,j}) if(v>=0){
                for(int p=g.off[v];p<g.off[v+1];++p){
                    int c=owner[g.a[p].j];if(c>=0)seen[c]=i;
                }
            }
            int c=0;while(seen[c]==i)++c;
            if(c==(int)blocks.size())blocks.emplace_back();
            owner[i]=c;if(j>=0){owner[j]=c;++paired;}
            blocks[c].push_back({i,j,w});
        }
        order.resize(blocks.size());iota(order.begin(),order.end(),0);
        for(int t=0;t<g.m;++t){
            auto e=g.e[t]; require(owner[e.u]>=0 && owner[e.v]>=0);
        }
    }
};

static __m256i gain(const Graph& g,int i,const State& x) {
    auto h=_mm256_setzero_si256();
    for(int t=g.off[i];t<g.off[i+1];++t){
        auto p=g.a[t];
        h=_mm256_add_epi32(h,_mm256_mullo_epi32(x[p.j].load(),_mm256_set1_epi32(p.w)));
    }
    return _mm256_sign_epi32(h,x[i].load());
}
static __m256i flip(__m256i x,__m256i take) {
    return _mm256_sub_epi32(_mm256_xor_si256(x,take),take);
}

template<bool verify>
static void sweep(Grouped& layout,const Graph& g,Window& l,Window& sampled,
                  RNG& r,ParallelRandom& rand8,State& x,State& chosen,Lanes& score,int* lut) {
    r.perm(layout.order);
    const auto zero=_mm256_setzero_si256();
    for(int c:layout.order){
        const auto& part=layout.blocks[c];
        auto cur=score.load(), best=cur;
        Lanes read;
        int visits=0;
        State old;
        if(verify)old=x;
        for(auto b:part) {
            int u=b.i,v=b.j;
            auto d=gain(g,u,x);
            if(v>=0){
                // Each one-site gain counts the internal edge. A joint flip leaves it unchanged.
                auto same=_mm256_sign_epi32(x[u].load(),x[v].load());
                auto twice=_mm256_sign_epi32(_mm256_set1_epi32(2*b.w),same);
                d=_mm256_sub_epi32(_mm256_add_epi32(d,gain(g,v,x)),twice);
            }
            auto p=_mm256_i32gather_epi32(lut,d,4);
            auto take=_mm256_cmpgt_epi32(p,rand8.next());
            auto good=_mm256_or_si256(_mm256_cmpgt_epi32(d,zero),
                                      _mm256_and_si256(_mm256_cmpeq_epi32(d,zero),take));
            for(int i:{u,v})if(i>=0){
                auto z=x[i].load();
                chosen[i].put(flip(z,good));
                x[i].put(flip(z,take));
                ++visits;
            }
            cur=_mm256_add_epi32(cur,_mm256_and_si256(d,take));
            best=_mm256_add_epi32(best,_mm256_max_epi32(d,zero));
        }
        l.visits+=8LL*visits;
        score.put(cur);read.put(best);
        auto complete=[&](int lane) {
            auto y=one(x,lane);
            for(auto b:part)for(int i:{b.i,b.j}) if(i>=0)y[i]=chosen[i].s[lane];
            return y;
        };
        if(verify)for(int a=0;a<8;++a){
            auto y=one(old,a), z=one(x,a), v=complete(a);
            require(g.score(z)==score.s[a] && g.score(v)==read.s[a]);
            int peak=g.score(y);
            require(part.size()<15);
            for(unsigned mask=0;mask<(1u<<part.size());++mask){
                auto candidate=y;
                for(int j=0;j<(int)part.size();++j) {
                    auto b=part[j];
                    if(b.j>=0){
                        require(z[b.i]*z[b.j]==y[b.i]*y[b.j]);
                        require(v[b.i]*v[b.j]==y[b.i]*y[b.j]);
                    }
                    if(mask>>j&1){
                        candidate[b.i]*=-1;
                        if(b.j>=0)candidate[b.j]*=-1;
                    }
                }
                peak=max(peak,g.score(candidate));
            }
            require(peak==read.s[a]);
        }
        int k=argmax(read);
        if(read.s[k]>l.best)l.save(read.s[k],complete(k));
        k=argmax(score);
        if(score.s[k]>sampled.best)sampled.save(score.s[k],one(x,k));
    }
}

static double temperature(double high,double begin,const Window& l) {
    const double p=min(1.,max(0.,(l.now()-begin)/max(1e-9,l.budget-begin)));
    return (1.-p)*high+p*.125;
}

API int check_pairs(int n,int m,const Edge* e,unsigned seed,int steps){
    try{
        require(n>=2 && n<=12);
        Graph g(n,m,e);
        Bits start(n,1);
        RNG r(seed*0x9e3779b97f4a7c15ULL+41);
        ParallelRandom rand8(r);
        Window l(g,start,60000.), s(g,start,60000.);
        l.begin();s.start=l.start;
        l.grid.set(1,&l.budget,0.);s.grid.set(1,&s.budget,0.);
        State x(n),chosen(n);Lanes score;
        Grouped layout;layout.build(g);
        const int cap=2*g.radius;
        vector<int> z(2*cap+1);
        int* lut=z.data()+cap;
        for(int step=0; step<steps; ++step) {
            for(auto& lane:x)for(int& spin:lane.s)spin=r.spin();
            for(int a=0;a<8;++a)score.s[a]=g.score(one(x,a));
            const double T=.125+step*.41;
            for(int h=-cap;h<=cap;++h)lut[h]=probability(1./(1.+exp(-h/T)));
            sweep<true>(layout,g,l,s,r,rand8,x,chosen,score,lut);
        }
        require(l.visits==8LL*n*steps);
        return 0;
    }catch(...){return 1;}
}
} // namespace direction
