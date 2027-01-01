// Evaluate two possible edge objectives on a common trajectory.
// No prediction, language identification or reference cut enters this file.
#include "../meaning_scale_v1/paired.cpp"
namespace routing {
using profile::require;

struct Site {
    int8_t s[8];
    __m256i load() const {
        return _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)s));
    }
    void put(__m256i x) {
        auto lo=_mm256_castsi256_si128(x), hi=_mm256_extracti128_si256(x,1);
        auto a=_mm_packs_epi32(lo,hi);
        _mm_storel_epi64((__m128i*)s,_mm_packs_epi16(a,a));
    }
};
static_assert(sizeof(Site)==8,"packed lanes");

struct Arena {
    const Graph& g;
    vector<Bits> blocks;
    Bits order;
    int reversed=0;
    explicit Arena(const Graph& graph):g(graph),blocks(g.blocks()),order(blocks.size()) {
        iota(order.begin(),order.end(),0);
        Bits by(g.n,-1);
        for(int j:order) for(int i:blocks[j]){
            require(by[i]<0);
            by[i]=j;
        }
        require(*min_element(by.begin(),by.end())>=0);
        for(int i=0;i<g.m;++i){
            auto e=g.e[i];
            require(abs(e.w)==1 && by[e.u]!=by[e.v]);
            reversed+=e.w<0;
        }
    }
};

// Rows are [block including the initial state, target, sample or completion, lane].
void fast(Arena& a,int assumption,unsigned seed,int sweeps,int *log){
    const auto& g=a.g;
    RNG r(0xda3e39cb94b95bdbULL+seed);
    ParallelRandom rng(r);
    vector<Site> x(g.n);
    for(auto& site:x)for(auto& h:site.s)h=(int8_t)r.spin();
    Lanes score[2]={};
    for(int k=0;k<8;++k)score[1].s[k]=a.reversed;
    for(int p=0;p<g.m;++p){
        auto [i,j,w]=g.e[p];
        for(int k=0;k<8;++k){
            int hit=x[i].s[k]!=x[j].s[k];
            score[0].s[k]+=hit;
            score[1].s[k]+=w*hit;
        }
    }
    auto record=[&](int t,const Lanes& best){
        memcpy(log,score[t].s,32);
        memcpy(log+8,best.s,32);
        log+=16;
    };
    record(0,score[0]); record(1,score[1]);
    int radius=g.radius;
    vector<int> prob(2*radius+1);
    int* lut=prob.data()+radius;
    const auto zero=_mm256_setzero_si256();
    const double high=max(1.,.5*g.rms);
    for(int sweep=0;sweep<sweeps;++sweep){
        double T=high+(.125-high)*sweep/(sweeps-1);
        for(int i=-radius;i<=radius;++i)lut[i]=(int)probability(1./(1.+exp(-i/T)));
        r.perm(a.order);
        for(int c:a.order){
            auto v0=score[0].load(),v1=score[1].load();
            auto b0=v0,b1=v1;
            for(int i:a.blocks[c]){
                auto f0=zero,f1=zero;
                for(int p=g.off[i];p<g.off[i+1];++p){
                    const auto e=g.a[p];
                    auto nbr=x[e.j].load();
                    f0=_mm256_add_epi32(f0,nbr);
                    f1=_mm256_add_epi32(f1,_mm256_sign_epi32(nbr,_mm256_set1_epi32(e.w)));
                }
                auto old=x[i].load();
                auto g0=_mm256_sign_epi32(f0,old),g1=_mm256_sign_epi32(f1,old);
                auto gain=assumption==0?g0:(assumption==1?g1:_mm256_srai_epi32(_mm256_add_epi32(g0,g1),1));
                auto threshold=_mm256_i32gather_epi32(lut,gain,4);
                auto change=_mm256_cmpgt_epi32(threshold,rng.next());
                x[i].put(_mm256_sub_epi32(_mm256_xor_si256(old,change),change));
                v0=_mm256_add_epi32(v0,_mm256_and_si256(change,g0));
                v1=_mm256_add_epi32(v1,_mm256_and_si256(change,g1));
                b0=_mm256_add_epi32(b0,_mm256_max_epi32(zero,g0));
                b1=_mm256_add_epi32(b1,_mm256_max_epi32(zero,g1));
            }
            Lanes a0,a1;
            score[0].put(v0);score[1].put(v1);a0.put(b0);a1.put(b1);
            record(0,a0);record(1,a1);
        }
    }
}

// Independent replay in unsigned, binary coordinates. Count matching and
// mismatching ports directly instead of using the SIMD local fields.
void scalar(Arena& a,int assumption,unsigned seed,int sweeps,
            const int* log,const int* witness,uint8_t* answers){
    const auto& g=a.g;
    RNG r(0xda3e39cb94b95bdbULL+seed);
    paired::RandomScalar rng(r);
    for(int z=0;z<32;++z)r();
    vector<Site> x(g.n);
    for(auto &site:x)for(auto& v:site.s)v=(int8_t)(r.spin()>0);
    int score[2][8]={},best[2][8]={};
    for(int i=0;i<g.n;++i){
        for(int p=g.off[i];p<g.off[i+1];++p){
            auto [j,s]=g.a[p];
            if(j<i)continue;
            for(int k=0;k<8;++k){
                int bit=x[i].s[k]^x[j].s[k];
                score[0][k]+=bit;
                score[1][k]+=bit^(s<0);
            }
        }
    }
    int step=0,completed=0;
    auto check=[&](const Bits& block){
        for(int t=0;t<2;++t)for(int v=0;v<2;++v){
            for(int k=0;k<8;++k)require(*log++==(v?best[t][k]:score[t][k]));
            for(int h=0;h<2;++h){
                int dst=t*4+v*2+h;
                int chosen=witness[2*dst],lane=witness[2*dst+1];
                if(chosen<0){
                    if(step==0){
                        require(chosen==-1 && lane==-1);
                        fill(answers+g.n*dst,answers+g.n*(dst+1),0);
                        ++completed;
                    }
                    continue;
                }
                if(chosen!=step)continue;
                require(4*h<=lane && lane<4*(h+1));
                auto out=answers+dst*g.n;
                for(int i=0;i<g.n;++i)out[i]=uint8_t(x[i].s[lane]);
                if(v)for(int i:block){
                    int votes[2]={};
                    for(int p=g.off[i];p<g.off[i+1];++p){
                        auto e=g.a[p];
                        votes[1^x[e.j].s[lane]^(t && e.w<0)]++;
                    }
                    if(votes[1]!=votes[0])out[i]=votes[1]>votes[0];
                }
                ++completed;
            }
        }
        ++step;
    };
    memcpy(best,score,sizeof(score));check({});
    vector<int> thresholds(2*g.radius+1);
    int* lut=thresholds.data()+g.radius;
    double start=max(1.,.5*sqrt(2.*g.m/g.n));
    for(int it=0;it<sweeps;++it){
        double T=start+(.125-start)*it/(sweeps-1);
        for(int z=-g.radius;z<=g.radius;++z){
            double p=1./(1.+exp(-z/T));
            lut[z]=(int)min(2147483647LL,llround(ldexp(p,31)));
        }
        r.perm(a.order);
        for(int c:a.order){
            memcpy(best,score,sizeof(score));
            for(int i:a.blocks[c]){
                int disagree[2][8]={};
                for(int p=g.off[i];p<g.off[i+1];++p){
                    auto [j,sign]=g.a[p];
                    int reversed=sign<0;
                    for(int k=0;k<8;++k){
                        int earns=x[i].s[k]^x[j].s[k];
                        disagree[0][k]+=earns;
                        disagree[1][k]+=earns^reversed;
                    }
                }
                int degree=g.off[i+1]-g.off[i];
                for(int lane=0;lane<8;++lane){
                    int gain[2]={degree-2*disagree[0][lane],degree-2*disagree[1][lane]};
                    int move=assumption==2?degree-disagree[0][lane]-disagree[1][lane]:gain[assumption];
                    bool flip=rng.word(lane)<(uint32_t)lut[move];
                    x[i].s[lane]^=static_cast<int8_t>(flip);
                    for(int t=0;t<2;++t){
                        if(flip)score[t][lane]+=gain[t];
                        best[t][lane]+=max(0,gain[t]);
                    }
                }
            }
            check(a.blocks[c]);
        }
    }
    require(completed==8);
}
} // namespace routing

API int routes(int n,int m,const Edge* edges,int d,unsigned seed,int sweeps,int cap,
               int* table,const int* events,uint8_t* answers){
    using namespace routing;
    try{
        require(0<n && n<1000000 && 0<m && m<2000000 && 0<=d && d<=2 &&
                seed>0 && 2<=sweeps && sweeps<=512 && table);
        Graph g(n,m,edges);
        Arena a(g);
        int rows=1+(int)a.order.size()*sweeps;
        require(cap>=rows);
        if(events){
            require(answers!=nullptr);
            scalar(a,d,seed,sweeps,table,events,answers);
        }else fast(a,d,seed,sweeps,table);
        return rows;
    }catch(...){return -1;}
}
