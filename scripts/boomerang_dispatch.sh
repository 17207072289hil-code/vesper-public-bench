#!/usr/bin/env bash
set -euo pipefail

# Pure sanitized MIT-only Boomerang 1v1 cloud compute dispatcher (zero private code/credentials)
MODE="${MODE:-nnue_sample}"
GAMES_PER_SHARD="${GAMES_PER_SHARD:-48}"
WAVE_ID="${WAVE_ID:-0}"
SHARD="${SHARD:-1}"
RUN_NO="${RUN_NO:-1}"

GLOBAL_SHARD=$(( WAVE_ID * 4 + SHARD - 1 ))
BASE_SEED=$(( 2026120600 + RUN_NO * 1000 + GLOBAL_SHARD * 17 ))

mkdir -p work_mit out_pkg
cd work_mit

echo "=== [Shard ${GLOBAL_SHARD}] Cloning official MIT chen-006/meow-ai-arena (boomerang/) ==="
git clone --depth 1 --filter=blob:none --sparse https://github.com/chen-006/meow-ai-arena.git mit_repo
cd mit_repo
git sparse-checkout set boomerang
cd ..

mkdir -p bins maps
cp mit_repo/boomerang/workspace/dart.hpp .
cp mit_repo/boomerang/workspace/maps/twinlakes.txt maps/
cp mit_repo/boomerang/workspace/maps/yinyang.txt maps/
cp mit_repo/boomerang/tournament/hidden/icefloes.txt maps/
cp mit_repo/boomerang/tournament/hidden/ruins.txt maps/
cp mit_repo/boomerang/tournament/hidden/skybridge.txt maps/
cp mit_repo/boomerang/tournament/hidden/stonecircle.txt maps/

FLAGS="-std=c++17 -O2 -I."
declare -A BOTS=(
  ["astra"]="mit_repo/boomerang/bots/gpt-6.2-astra/player.cpp"
  ["fable"]="mit_repo/boomerang/bots/claude-fable-5.2/player.cpp"
  ["opus"]="mit_repo/boomerang/bots/claude-opus-5.5/player.cpp"
  ["carbon"]="mit_repo/boomerang/bots/gemini-4-carbon/player.cpp"
  ["sol"]="mit_repo/boomerang/bots/gpt-6.2-sol/player.cpp"
  ["hydrogen"]="mit_repo/boomerang/bots/gemini-4-hydrogen/player.cpp"
  ["grok"]="mit_repo/boomerang/bots/grok-4.7/player.cpp"
  ["glm"]="mit_repo/boomerang/bots/glm-5.3/player.cpp"
  ["deepseek"]="mit_repo/boomerang/bots/deepseek-v4.1-flash/player.cpp"
)

echo "=== Compiling 9 MIT official bots in parallel ==="
for name in "${!BOTS[@]}"; do
  g++ $FLAGS "${BOTS[$name]}" -o "bins/$name" &
done
wait

cat << 'EOF' > mit_runner.cpp
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "dart.hpp"
using namespace dart;

struct BP { pid_t pid=-1; int in=-1, out=-1; std::string buf; bool alive=false; };
static bool start_bot(const std::string& path, BP& b) {
    int a[2], c[2]; if (pipe(a)||pipe(c)) return false;
    pid_t pid = fork();
    if (pid == 0) {
        dup2(a[0],0); dup2(c[1],1);
        int dn=open("/dev/null",1); if(dn>=0){dup2(dn,2);close(dn);}
        close(a[0]);close(a[1]);close(c[0]);close(c[1]);
        execl(path.c_str(), path.c_str(), (char*)nullptr); _exit(127);
    }
    close(a[0]); close(c[1]); b.pid=pid; b.in=a[1]; b.out=c[0]; b.alive=true; return true;
}
static bool write_all(int fd, const std::string& s) {
    const char* p=s.data(); size_t r=s.size();
    while(r>0){ ssize_t n=write(fd,p,r); if(n<=0) return false; p+=n; r-=n; }
    return true;
}
static bool rline(BP& b, std::string& out, int ms) {
    out.clear();
    while (true) {
        auto pos = b.buf.find('\n');
        if (pos != std::string::npos) { out=b.buf.substr(0,pos); b.buf.erase(0,pos+1); return true; }
        struct pollfd pfd{b.out, POLLIN, 0};
        if (poll(&pfd, 1, ms) <= 0) return false;
        char t[512]; ssize_t n=read(b.out,t,sizeof(t)); if(n<=0) return false;
        b.buf.append(t,n);
    }
}
static inline int8_t clamp8(i64 v){ return (int8_t)iclamp(v,-127,127); }
static inline int8_t sc8(i64 v, i64 div){ return clamp8(rdiv(v*127, div)); }

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    if (argc < 6) return 1;
    std::string map_p=argv[1], b0=argv[2], b1=argv[3], out_jsonl=argv[4];
    u64 seed = std::stoull(argv[5]);
    bool emit_samples = (argc > 6 && std::string(argv[6]) == "1");

    std::ifstream ifs(map_p); std::ostringstream oss; oss << ifs.rdbuf();
    auto mp = std::make_shared<Map>(); if (!parse_map(oss.str(), *mp).empty()) return 2;
    Config cf; cf.mode = M_DUEL; Game g(cf, mp, false, seed);
    BP bs[2]; if (!start_bot(b0, bs[0]) || !start_bot(b1, bs[1])) return 3;
    for(int k=0;k<2;++k){
        GameInfo gi; gi.cfg=cf; gi.map=mp; gi.n=2; gi.seat=k;
        for(int i=0;i<2;++i){gi.team[i]=g.p[i].team; gi.spx[i]=g.spx[i]; gi.spy[i]=g.spy[i];}
        gi.step_ms=10; gi.first_ms=1000;
        write_all(bs[k].in, protocol_header(gi));
    }
    struct Rec { i64 t; int seat; int f[12]; };
    std::vector<Rec> recs;
    Action acts[MAXP];
    while(!g.over){
        for(int k=0;k<2;++k){
            Obs ob = g.observe(k);
            if(emit_samples && (g.t % 2 == 0)){
                const Player& me=ob.p[k]; const Player& op=ob.p[1-k];
                const Dart& md=ob.d[k]; const Dart& od=ob.d[1-k];
                Rec r{}; r.t=g.t; r.seat=k;
                r.f[0]=op.vis?sc8(op.x-me.x,10000):0;
                r.f[1]=op.vis?sc8(op.y-me.y,10000):0;
                r.f[2]=op.vis?sc8(ilen(op.x-me.x,op.y-me.y),12000):127;
                r.f[3]=sc8(me.vx,750); r.f[4]=sc8(me.vy,750);
                r.f[5]=op.vis?sc8(op.vx,750):0; r.f[6]=op.vis?sc8(op.vy,750):0;
                r.f[7]=(int)md.st; r.f[8]=(int)od.st;
                r.f[9]=(int)me.cd; r.f[10]=(int)op.cd;
                r.f[11]=op.vis?1:0;
                recs.push_back(r);
            }
            acts[k]=Action{}; acts[k].ok=false;
            if(!bs[k].alive) continue;
            if(!write_all(bs[k].in, protocol_step(ob))){ bs[k].alive=false; g.retire(k); continue; }
            std::string ln;
            if(!rline(bs[k], ln, g.t==0?4000:1000)){ bs[k].alive=false; g.retire(k); continue; }
            acts[k]=parse_action(ln, cf);
        }
        g.step(acts);
    }
    for(int k=0;k<2;++k){ close(bs[k].in); close(bs[k].out); kill(bs[k].pid, SIGKILL); waitpid(bs[k].pid,nullptr,0); }

    if(emit_samples && !recs.empty()){
        std::ofstream ofs(out_jsonl, std::ios::app);
        for(const auto& r : recs){
            double z = (g.winner < 0) ? 0.0 : (g.winner == r.seat ? 1.0 : -1.0);
            double y = z * std::pow(0.985, double(g.t - 1 - r.t));
            ofs << "{\"t\":" << r.t << ",\"y\":" << y << ",\"f\":["
                << r.f[0]<<","<<r.f[1]<<","<<r.f[2]<<","<<r.f[3]<<","<<r.f[4]<<","<<r.f[5]<<","
                << r.f[6]<<","<<r.f[7]<<","<<r.f[8]<<","<<r.f[9]<<","<<r.f[10]<<","<<r.f[11]<<"]}\n";
        }
    }
    printf("{\"winner\":%lld,\"steps\":%lld,\"c0\":\"%s\",\"c1\":\"%s\"}\n",
        (long long)g.winner, (long long)g.t, CAUSE_NAME[g.p[0].cause], CAUSE_NAME[g.p[1].cause]);
    return 0;
}
EOF
g++ -std=c++17 -O3 -I. mit_runner.cpp -o mit_runner

python3 - << 'PYEOF'
import os, subprocess, json, concurrent.futures

mode = os.environ.get("MODE", "nnue_sample")
pairs = int(os.environ.get("GAMES_PER_SHARD", "48"))
gshard = int(os.environ.get("WAVE_ID", "0")) * 4 + int(os.environ.get("SHARD", "1")) - 1
base_seed = 2026120600 + int(os.environ.get("RUN_NO", "1")) * 1000 + gshard * 17
maps = ["maps/twinlakes.txt","maps/yinyang.txt","maps/icefloes.txt","maps/ruins.txt","maps/skybridge.txt","maps/stonecircle.txt"]
bots = ["astra","fable","opus","carbon","sol","hydrogen","grok","glm","deepseek"]
matchups = [(bots[i], bots[j]) for i in range(len(bots)) for j in range(i+1, len(bots))]

emit = "1" if mode == "nnue_sample" else "0"
out_jsonl = f"../out_pkg/boom_{mode}_s{gshard}.jsonl"

def run_pair(idx):
    b0, b1 = matchups[(gshard * 7 + idx) % len(matchups)]
    mp = maps[(gshard + idx) % len(maps)]
    seed = base_seed + idx
    res = []
    for sw in (0, 1):
        p0, p1 = (b1, b0) if sw else (b0, b1)
        out = subprocess.check_output(["./mit_runner", mp, f"bins/{p0}", f"bins/{p1}", out_jsonl + f".t{idx%4}", str(seed), emit], text=True).strip()
        r = json.loads(out)
        r["b0"], r["b1"], r["map"], r["seed"] = p0, p1, os.path.basename(mp), seed
        res.append(r)
    return res

stats = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for pair_res in ex.map(run_pair, range(pairs)):
        stats.extend(pair_res)

with open(f"../out_pkg/stats_{mode}_s{gshard}.json", "w") as f:
    json.dump({"shard": gshard, "mode": mode, "games": len(stats), "results": stats}, f)

if emit == "1":
    with open(out_jsonl, "w") as out_f:
        for t in range(4):
            tf = out_jsonl + f".t{t}"
            if os.path.exists(tf):
                with open(tf) as inf:
                    out_f.write(inf.read())
                os.remove(tf)
    subprocess.check_call(["gzip", "-6", out_jsonl])

print(f"Shard {gshard} finished {len(stats)} games in mode={mode}")
PYEOF
