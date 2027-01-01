// Eight signs at one vertex occupy one byte. A single table fetch expands
// eight exact weighted contributions. All sums are checked against int8 limits.
namespace compact {
using profile::require;
using Word = uint64_t;
struct Entry {int i, end;};
struct Neighbor {int j, address;};
struct Column {
    vector<Entry> visits;
    vector<Neighbor> edge;
};
struct PackedGraph {
    vector<Word> table;
    vector<Column> columns;
    Bits order;
    explicit PackedGraph(const Graph& g, bool heat) {
        require(g.radius<=127);
        int high=1;
        for(int t=0;t<g.m;++t)high=max(high,abs(g.e[t].w));
        table.resize(high*256);
        for(int v=1;v<=high;++v)for(unsigned x=0;x<256;++x){
            Word word=0;
            for(int a=0;a<8;++a){
                int sign=((x>>a)&1)?-1:1;
                word|=Word(static_cast<unsigned char>(v*sign))<<(8*a);
            }
            table[(v-1)*256+x]=word;
        }
        vector<Bits> blocks;
        if(heat)blocks=g.blocks();
        else {
            blocks.emplace_back(g.n);
            iota(blocks[0].begin(),blocks[0].end(),0);
        }
        order.resize(blocks.size());iota(order.begin(),order.end(),0);
        columns.resize(blocks.size());
        for(size_t c=0;c<blocks.size();++c){
            auto& b=columns[c];
            b.visits.reserve(blocks[c].size());
            int count=0;
            for(int i:blocks[c])count+=g.off[i+1]-g.off[i];
            b.edge.reserve(count);
            for(int i:blocks[c]){
                for(int t=g.off[i];t<g.off[i+1];++t){
                    auto [j,w]=g.a[t];
                    int idx=(abs(w)-1)*256+(w<0?255:0);
                    b.edge.push_back({j,idx});
                }
                b.visits.push_back({i,(int)b.edge.size()});
            }
        }
    }
    __m128i lane(unsigned index) const {
        return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&table[index]));
    }
    __m128i term(const Neighbor& e,const Rows& x)const {
        return lane(e.address^x[e.j]);
    }
};

struct Halt{};
struct Trace {
    Rows signsnow;
    int values[8];
    int best;
    Bits best_x;
    Trace(const State& x,const Lanes& s, int b, Bits y):
        signsnow(x.size()),best(b),best_x(move(y)) {
        for(int i=0;i<(int)x.size();++i)signsnow[i]=signs(x[i]);
        copy(s.s,s.s+8,values);
    }
};

static Bits recorded(const PackedLog& p) {
    Bits out(p.w.n);
    for(int i=0;i<p.w.n;++i)out[i]=p.restart(i);
    return out;
}

template<bool heat, bool verify=false>
static void search(const Graph& g,PackedLog& rec,RNG& r,const vector<Trace>* reference=nullptr) {
    auto& l=rec.w;
    PackedGraph h(g,heat);
    ParallelRandom random8(r);
    Rows x(g.n,0),chosen(g.n,0);
    Lanes score,read;
    Bits initial(g.n);
    for(int k=0;k<8;++k){
        for(int i=0;i<g.n;++i){
            initial[i]=r.spin();
            if(initial[i]<0)x[i]|=(1u<<k);
        }
        score.s[k]=g.score(initial);
    }
    rec.update(score,x);
    const auto zero=_mm256_setzero_si256();
    vector<int> t(2*g.radius+1);int* lut=t.data()+g.radius;
    const double high=max(1.,.5*g.rms);
    const double begin=l.now();
    for(int sweep=0;verify?sweep<8:l.more();++sweep){
        double temp=verify ? high*pow(.125/high,double(sweep)/7)
                           : direction::temperature(high,begin,l);
        for(int u=-g.radius;u<=g.radius;++u)
            lut[u]=probability(heat?1./(1.+exp(-u/temp)):exp(min(0.,u/temp)));
        if(heat)r.perm(h.order);
        for(int c:h.order){
            auto& b=h.columns[c];
            auto cur=score.load(),peak=cur;
            auto threshold=_mm256_set1_epi32(l.best);
            int off=0;
            for(const auto& site:b.visits){
                int i=site.i;
                const int end=site.end;
                auto field=_mm_setzero_si128();
                if(off+4<=end){
                    auto v=_mm_add_epi8(h.term(b.edge[off],x),h.term(b.edge[off+1],x));
                    auto w=_mm_add_epi8(h.term(b.edge[off+2],x),h.term(b.edge[off+3],x));
                    field=_mm_add_epi8(v,w);off+=4;
                }
                for(;off<end;++off)field=_mm_add_epi8(field,h.term(b.edge[off],x));
                auto old=x[i];
                auto gain=_mm256_cvtepi8_epi32(_mm_sign_epi8(field,h.lane(old)));
                if(verify){
                    Lanes test;test.put(gain);
                    for(int k=0;k<8;++k){
                        int q=0;
                        for(int t=g.off[i];t<g.off[i+1];++t){
                            auto [j,w]=g.a[t];
                            q+=(((x[i]^x[j])>>k)&1)?-w:w;
                        }
                        require(test.s[k]==q);
                    }
                }
                auto chance=_mm256_i32gather_epi32(lut,gain,4);
                auto take=_mm256_cmpgt_epi32(chance,random8.next());
                if(heat) {
                    auto good=_mm256_or_si256(_mm256_cmpgt_epi32(gain,zero),
                                               _mm256_and_si256(_mm256_cmpeq_epi32(gain,zero),take));
                    chosen[i]=old^_mm256_movemask_ps(_mm256_castsi256_ps(good));
                    peak=_mm256_add_epi32(peak,_mm256_max_epi32(gain,zero));
                }else{
                    take=_mm256_or_si256(take,_mm256_cmpgt_epi32(gain,_mm256_set1_epi32(-1)));
                }
                x[i]=old^_mm256_movemask_ps(_mm256_castsi256_ps(take));
                cur=_mm256_add_epi32(cur,_mm256_and_si256(take,gain));
                if(!heat){
                    auto improved=_mm256_cmpgt_epi32(cur,threshold);
                    if(!_mm256_testz_si256(improved,improved)){
                        score.put(cur);rec.update(score,x);
                        threshold=_mm256_set1_epi32(l.best);
                    }
                }
            }
            score.put(cur);
            l.visits+=8LL*b.visits.size();
            if(heat){
                auto improves=_mm256_cmpgt_epi32(peak,threshold);
                if(!_mm256_testz_si256(improves,improves)){
                    read.put(peak);
                    rec.update(read,x);
                    auto& y=rec.events.back().rows;
                    for(const auto& site:b.visits)y[site.i]=chosen[site.i];
                }
            }
        }
        if(verify){
            const auto& ref=reference->at(sweep);
            require(ref.signsnow==x && ref.best==l.best && ref.best_x==recorded(rec));
            require(equal(score.s,score.s+8,ref.values));
        }
    }
    rec.finish();
}

// Check every lane, every field, and the earliest best assignment against
// the original calls. Match the RNG state at the end of eight complete sweeps.
API int test_compact(int n,int m,const Edge* e,unsigned seed,int heat){
    try{
        Graph g(n,m,e);
        Bits start(n,1);
        Window l(g,start,60000), sampled(g,start,60000), other(g,start,60000);
        for(Window* a:{&l,&sampled,&other}){a->grid.set(1,&a->budget,0.);a->begin();}
        PackedLog p(l),packed(other);
        vector<Trace> history;
        RNG r(0xda3e39cb94b95bdbULL+seed), ref=r;
        try{
            if(heat){
                block_search(g,l,sampled,ref,5,[&](const State& x,const Lanes& score,int z,int length){
                    history.emplace_back(x,score,l.best,l.history.back().x);
                    if(z==8)throw Halt();
                });
            }else{
                sites(g,p,ref,12,[&](const State& x,const Lanes& score,const PackedLog& log,int i,int z){
                    if(i!=n-1 || z<0)return;
                    history.emplace_back(x,score,l.best,recorded(log));
                    if(z==7)throw Halt();
                });
            }
        }catch(const Halt&){}
        require(history.size()==8);
        if(heat)search<true,true>(g,packed,r,&history);
        else search<false,true>(g,packed,r,&history);
        require(ref.x==r.x && other.visits==64LL*n && other.best==l.best);
        return 0;
    }catch(...){return 1;}
}
} // namespace compact
