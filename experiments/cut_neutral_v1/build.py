"""Specialize the checked compact loop by local transition, independently of grouping."""

from pathlib import Path
import hashlib

from experiments.cut_compact_v1 import build as base
from experiments.cut_compact_v1.build import ORIG, change, digest, worker_lock, load

MODES = {
    "heat": (81, True, 0),
    "neutral": (82, True, 1),
    "metro": (83, True, 2),
    "site_heat": (84, False, 0),
    "site_neutral": (85, False, 1),
    "site_metro": (86, False, 2),
}


def fingerprint():
    h = hashlib.sha256(base.fingerprint().encode())
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


DIR = ORIG.BASE / "native" / ("neutral-" + fingerprint())
LIB = DIR / ("neutral." + ORIG.EXT)
SRC = DIR / "neutral.cpp"


def header():
    x = base.HEADER.read_text(encoding="utf8")
    x = change(
        x,
        "template<bool heat, bool verify=false>",
        "template<bool heat, bool verify=false, int law=(heat?0:2)>",
    )
    x = change(x, "probability(heat?", "probability(law!=2?")
    x = change(
        x,
        """                }else{
                    take=_mm256_or_si256(take,_mm256_cmpgt_epi32(gain,_mm256_set1_epi32(-1)));
                }
                x[i]""",
        """                }
                x[i]""",
    )
    x = change(
        x,
        "auto take=_mm256_cmpgt_epi32(chance,random8.next());",
        """auto noise=random8.next();
                auto take=_mm256_cmpgt_epi32(chance,noise);
                if(law==1)take=_mm256_or_si256(take,_mm256_cmpeq_epi32(gain,zero));
                if(law==2)take=_mm256_or_si256(take,_mm256_cmpgt_epi32(gain,_mm256_set1_epi32(-1)));
                if(verify){
                    Lanes u,d,b;
                    u.put(noise);d.put(gain);b.put(take);
                    for(int a=0;a<8;++a){
                        int v=d.s[a];
                        double p=(law==2?min(1.,exp(v/temp)):1./(1.+exp(-v/temp)));
                        bool fixed=(law==1 && v==0)||(law==2 && v>=0);
                        bool change=fixed || static_cast<unsigned>(u.s[a])<probability(p);
                        require(change==(b.s[a]!=0));
                    }
                }""",
    )
    x = change(
        x,
        "if(verify){\n            const auto& ref=",
        """if(verify){
            for(int a=0;a<8;++a){
                Bits trial(g.n);
                for(int i=0;i<g.n;++i)trial[i]=1-2*((x[i]>>a)&1);
                require(g.score(trial)==score.s[a] && l.best>=score.s[a]);
            }
            require(g.score(recorded(rec))==l.best);
        }
        if(verify && reference){
            const auto& ref=""",
    )
    test = """
API int verify_transition(int n,int m,const Edge* e,unsigned seed,int code){
    try{
        Graph g(n,m,e);
        Bits initial(n,1);
        Window l(g,initial,60000.);
        l.grid.set(1,&l.budget,0.);l.begin();
        RNG r(0xda3e39cb94b95bdbULL+seed);
        PackedLog p(l);
        switch(code){
"""
    for code, group, rule in MODES.values():
        test += f"case {code}: search<{str(group).lower()},true,{rule}>(g,p,r);break;\n"
    test += """
            default:return 2;
        }
        require(l.visits==64LL*n);
        return 0;
    }catch(...){return 1;}
}
"""
    return change(x, "} // namespace compact", test + "} // namespace compact")


def kernel():
    src = base.kernel()
    src = change(src, f'#include "{base.HEADER.as_posix()}"', header())
    cond = " || ".join(f"method=={code}" for code, grp, rule in MODES.values())
    src = change(
        src, "method==65 || method==72)", f"method==65 || method==72 || {cond})"
    )
    cases = "".join(
        f"if(method=={code})compact::search<{str(grp).lower()},false,{rule}>(g,p,r);\n                else "
        for code, grp, rule in MODES.values()
    )
    return change(
        src, "if(method==65)compact::search", cases + "if(method==65)compact::search"
    )


def check():
    m = load(DIR / "built.json")
    if m["source"] != fingerprint() or m["binary"] != digest(LIB):
        raise ValueError("kernel identity")
    return m["binary"]


if __name__ == "__main__":
    with worker_lock(DIR.parent / "compile.lock"):
        DIR.mkdir(parents=True, exist_ok=True)
        if not (DIR / "built.json").is_file():
            SRC.write_text(kernel(), encoding="utf8", newline="\n")
            ORIG.compile_library(SRC, DIR, LIB, fingerprint())
        print(LIB, check())
