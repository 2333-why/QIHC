#pragma once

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
