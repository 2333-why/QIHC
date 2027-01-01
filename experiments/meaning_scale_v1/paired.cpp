// One stochastic trajectory. No incumbent participates in future draws.
#include "../cut_profile_v1/profile.cpp"

namespace paired {
using profile::require;
struct Record {
    Bits x;
    int score;
    Record(const Graph& g,const Bits& initial):x(initial),score(g.score(initial)){}
    void offer(const Lanes& value,const State& y,const Bits& block,
               const State* replace=nullptr,int corner=0){
        int lane=argmax(value);
        if(value.s[lane]<=score)return;
        score=value.s[lane];
        x=one(y,lane);
        if(replace)for(int i:block)x[i]=(*replace)[i].s[lane];
        else if(corner)for(int i:block)x[i]=corner;
    }
};

struct RandomScalar {
    uint32_t a[8],b[8],c[8],d[8];
    static uint32_t rotate(uint32_t x,int k){return (x<<k)|(x>>(32-k));}
    explicit RandomScalar(RNG r){
        for(auto group:{a,b,c,d})for(int i=0;i<8;++i)group[i]=r();
    }
    uint32_t word(int k) {
        const auto out=rotate(a[k]+d[k],7)+a[k];
        auto t=b[k]<<9;
        c[k]^=a[k]; d[k]^=b[k]; b[k]^=c[k]; a[k]^=d[k];
        c[k]^=t; d[k]=rotate(d[k],11);
        return out>>1;
    }
};

template<bool scalar>
void sample(const Graph& g,const profile::Kernel& k,const Bits& initial,
            unsigned seed,int sweeps,int* history,Bits* assignment,int* meta){
    RNG r(0xda3e39cb94b95bdbULL+seed);
    RandomScalar slow(r);
    ParallelRandom fast(r);
    auto blocks=g.blocks();
    Bits order(blocks.size());
    iota(order.begin(),order.end(),0);
    Bits color(g.n,-1);
    for(int c:order)for(int i:blocks[c]){
        require(color[i]<0);color[i]=c;
    }
    for(int q=0;q<g.m;++q)require(color[g.e[q].u]!=color[g.e[q].v]);
    State x(g.n),maximal(g.n),partial(g.n);
    Lanes score,prefix,ideal,down,up;
    for(int lane=0;lane<8;++lane){
        for(int i=0;i<g.n;++i)x[i].s[lane]=r.spin();
        score.s[lane]=g.score(one(x,lane));
    }
    Record sample(g,initial),permuted(g,initial),completed(g,initial);
    for(Record* t:{&sample,&permuted,&completed})t->offer(score,x,order);
    int radius=g.radius;
    require(radius>0 && radius<4096);
    vector<int> probabilities(2*radius+1);
    int* lut=probabilities.data()+radius;
    const double high=max(1.,.5*g.rms);
    const auto zero=_mm256_setzero_si256();
    meta[6]=(int)blocks.size();meta[7]=radius;
    for(int sweep=0;sweep<sweeps;++sweep){
        const double temp=high+(.125-high)*sweep/(sweeps-1);
        for(int i=-radius;i<=radius;++i) {
            double p=1./(1.+exp(-i/temp));
            lut[i]=probability(p);
            if(scalar)require(lut[i]==(int)min(2147483647LL,llround(ldexp(p,31))));
        }
        r.perm(order);
        for(int c:order){
            const auto& free=blocks[c];
            if constexpr(scalar){
                prefix=ideal=down=up=score;
                for(int i:free){
                    // Recompute the two raw incident scores and replace the old one.
                    int s0[8]={},s1[8]={};
                    for(int u=g.off[i];u<g.off[i+1];++u){
                        auto e=g.a[u];
                        for(int h=0;h<8;++h){
                            if(x[e.j].s[h]>0)s0[h]+=e.w;
                            else s1[h]+=e.w;
                        }
                    }
                    for(int h=0;h<8;++h){
                        int old=x[i].s[h], current=old<0?s0[h]:s1[h];
                        int alternative=old<0?s1[h]:s0[h];
                        bool flip=slow.word(h)<uint32_t(lut[alternative-current]);
                        int y=flip?-old:old;
                        int after=y<0?s0[h]:s1[h];
                        score.s[h]+=after-current;
                        prefix.s[h]+=max(current,after)-current;
                        ideal.s[h]+=max(s0[h],s1[h])-current;
                        down.s[h]+=s0[h]-current;
                        up.s[h]+=s1[h]-current;
                        x[i].s[h]=y;
                        maximal[i].s[h]=s0[h]==s1[h]?y:(s1[h]>s0[h]?1:-1);
                        partial[i].s[h]=after>current?y:old;
                    }
                }
            }else{
                auto a=score.load(),b=a,d=a,f=a,w=a;
                for(int i:free){
                    auto field=zero;
                    for(int p=g.off[i];p<g.off[i+1];++p){
                        auto e=g.a[p];
                        field=_mm256_add_epi32(field,_mm256_mullo_epi32(x[e.j].load(),_mm256_set1_epi32(e.w)));
                    }
                    auto before=x[i].load();
                    auto gain=_mm256_sign_epi32(field,before);
                    auto flip=_mm256_cmpgt_epi32(_mm256_i32gather_epi32(lut,gain,4),fast.next());
                    auto pos=_mm256_cmpgt_epi32(gain,zero);
                    auto take=_mm256_or_si256(pos,_mm256_and_si256(flip,_mm256_cmpeq_epi32(gain,zero)));
                    auto move=[&](const __m256i mask){return _mm256_sub_epi32(_mm256_xor_si256(before,mask),mask);};
                    x[i].put(move(flip));
                    partial[i].put(move(_mm256_and_si256(flip,pos)));
                    maximal[i].put(move(take));
                    auto better=_mm256_max_epi32(zero,gain);
                    a=_mm256_add_epi32(a,_mm256_and_si256(flip,gain));
                    b=_mm256_add_epi32(b,_mm256_and_si256(flip,better));
                    d=_mm256_add_epi32(d,better);
                    f=_mm256_add_epi32(f,_mm256_and_si256(gain,_mm256_cmpgt_epi32(before,zero)));
                    w=_mm256_add_epi32(w,_mm256_and_si256(gain,_mm256_cmpgt_epi32(zero,before)));
                }
                score.put(a);prefix.put(b);ideal.put(d);down.put(f);up.put(w);
            }
            // Recording is strictly observational. Include the all-zero and all-one
            // corners even though neither one is required for this implementation.
            sample.offer(score,x,free);
            permuted.offer(prefix,x,free,&partial);
            permuted.offer(down,x,free,nullptr,-1);
            permuted.offer(up,x,free,nullptr,1);
            completed.offer(ideal,x,free,&maximal);
        }
        require(sample.score<=permuted.score && permuted.score<=completed.score);
        history[3*sweep]=k.value(sample.score);
        history[3*sweep+1]=k.value(permuted.score);
        history[3*sweep+2]=k.value(completed.score);
    }
    for(int i=0;i<8;++i)require(g.score(one(x,i))==score.s[i]);
    int j=0;
    for(Record* t:{&sample,&permuted,&completed}){
        require(t->score==g.score(t->x));
        assignment[j++]=k.expand(t->x);
    }
}
}

API int coupled(int n,int m,const Edge* edges,unsigned seed,int sweeps,
                int scalar,int* history,unsigned char* answers,int* meta){
    using namespace profile;
    try {
        require(sweeps>=2 && sweeps<=4096 && n>0 && seed>0);
        Graph original(n,m,edges);
        Bits warm(n),out[3];
        int value=warm_cut(n,m,edges,seed,warm.data());
        require(value>=0 && value==original.score(warm));
        Kernel k(n);k.build(original,3,true);
        auto initial=k.restrict_to(warm);
        auto start=k.expand(initial);
        int base=original.score(start);
        require(base>=value);
        meta[0]=(int)k.index.size();meta[1]=(int)k.edges.size();
        meta[2]=k.offset;meta[3]=k.scale;meta[4]=value;meta[5]=base;
        meta[6]=meta[7]=0;
        if(initial.empty()){
            require(base==k.value(0));
            for(auto &y:out)y=start;
            fill(history,history+3*sweeps,base);
        }else{
            Graph g(meta[0],meta[1],k.edges.data());
            require(k.value(g.score(initial))==base);
            if(scalar)paired::sample<true>(g,k,initial,seed,sweeps,history,out,meta);
            else paired::sample<false>(g,k,initial,seed,sweeps,history,out,meta);
        }
        for(int i=0;i<3;++i){
            require(original.score(out[i])==history[3*(sweeps-1)+i]);
            for(int j=0;j<n;++j)answers[i*n+j]=out[i][j]>0;
        }
        return 0;
    }catch(...){return 1;}
}
