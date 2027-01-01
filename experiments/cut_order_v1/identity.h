// Per-sweep instrumentation is enabled only for uncharged unit tests.
template<int law>
static void same_path(const Graph& g, unsigned seed) {
    Bits fallback(g.n, 1);
    Window a(g, fallback, 60000.), b(g, fallback, 60000.);
    for(auto* w : {&a, &b}) {
        w->grid.set(1, &w->budget, 0.);
        w->begin();
    }
    RNG r(0xda3e39cb94b95bdbULL + seed), other = r;
    PackedLog pa(a), pb(b);
    vector<Rows> x, y;
    search<true, true, law, true>(g,pa,r,nullptr,&x);
    search<false,true, law, true>(g,pb,other,nullptr,&y);
    require(x.size()==8 && x==y && r.x==other.x);
    require(a.visits==64LL*g.n && a.visits==b.visits && a.best>=b.best);
}

API int compare_paths(int n,int m,const Edge* e,unsigned seed,int law) {
    try {
        Graph g(n,m,e);
        if(law==0) same_path<0>(g,seed);
        else if(law==1) same_path<1>(g,seed);
        else if(law==2) same_path<2>(g,seed);
        else return 2;
        return 0;
    } catch(...) { return 1; }
}
