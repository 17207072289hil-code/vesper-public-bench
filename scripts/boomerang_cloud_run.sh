#!/usr/bin/env bash
set -euo pipefail

# Pure sanitized MIT public cloud runner for Boomerang 1v1 (dartfu-v3).
# Only uses upstream MIT repo (chen-006/meow-ai-arena) official bots & dart.hpp.
# Zero private source code, zero credentials, zero personal data.

export MODE="${MODE:-nnue_sample}"
export GAMES_PER_SHARD="${GAMES_PER_SHARD:-240}"
export WAVE_ID="${WAVE_ID:-1}"
export SHARD="${SHARD:-1}"
export RUN_NO="${RUN_NO:-1}"

GLOBAL_SHARD=$(( (WAVE_ID - 1) * 4 + SHARD ))
export BASE_SEED=$(( 2026120600 + RUN_NO * 1000 + GLOBAL_SHARD * 100 ))

mkdir -p work out_pkg

echo "=== [1/4] Sparse-cloning official MIT repo chen-006/meow-ai-arena ==="
git clone --depth 1 --filter=blob:none --sparse https://github.com/chen-006/meow-ai-arena.git work/repo
(cd work/repo && git sparse-checkout set boomerang/workspace boomerang/bots boomerang/tournament/hidden)

mkdir -p work/maps work/bots_bin
cp work/repo/boomerang/workspace/maps/twinlakes.txt work/maps/
cp work/repo/boomerang/workspace/maps/yinyang.txt work/maps/
cp work/repo/boomerang/tournament/hidden/icefloes.txt work/maps/
cp work/repo/boomerang/tournament/hidden/ruins.txt work/maps/
cp work/repo/boomerang/tournament/hidden/skybridge.txt work/maps/
cp work/repo/boomerang/tournament/hidden/stonecircle.txt work/maps/

echo "=== [2/4] Compiling official MIT Top-9 AI bots ==="
BOT_FLAGS="-std=c++17 -O2 -s -Iwork/repo/boomerang/workspace"
BOTS=(
  "astra:gpt-6.2-astra"
  "fable:claude-fable-5.2"
  "opus:claude-opus-5.5"
  "carbon:gemini-4-carbon"
  "sol:gpt-6.2-sol"
  "hydrogen:gemini-4-hydrogen"
  "grok:grok-4.7"
  "glm:glm-5.3"
  "deepseek:deepseek-v4.1-flash"
)
for entry in "${BOTS[@]}"; do
  name="${entry%%:*}"
  dir="${entry#*:}"
  g++ $BOT_FLAGS "work/repo/boomerang/bots/${dir}/player.cpp" -o "work/bots_bin/${name}" &
done
wait
ls -lh work/bots_bin/

echo "=== [3/4] Compiling sanitized 32D feature sampler & match runner ==="
cat << 'EOF' > work/cloud_sampler.cpp
#include <algorithm>
#include <array>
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

static inline int8_t clamp_i8(i64 v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return (int8_t)v;
}
static inline int8_t scale_i8(i64 v, i64 denom) {
    if (denom <= 0) return 0;
    return clamp_i8(rdiv(v * 127, denom));
}

static void extract_32d(const GameInfo& gi, const Obs& o, int8_t out[32]) {
    std::memset(out, 0, 32);
    const Config& cf = gi.cfg;
    const Map& M = gi.M();
    int me_s = o.seat, op_s = 1 - o.seat;
    const Player& me = o.p[me_s];
    const Player& op = o.p[op_s];
    const Dart& md = o.d[me_s];
    const Dart& od = o.d[op_s];

    i64 vmax = std::max(cf.dash_v, cf.run_v);
    i64 dx = 0, dy = 0, dist = 12000;
    if (op.alive && op.vis) {
        dx = op.x - me.x; dy = op.y - me.y; dist = ilen(dx, dy);
        out[0] = scale_i8(dx, 10000);
        out[1] = scale_i8(dy, 10000);
        out[2] = scale_i8(dist, 12000);
    } else {
        out[2] = 127;
    }
    out[3] = scale_i8(me.vx, vmax);
    out[4] = scale_i8(me.vy, vmax);
    if (op.alive && op.vis) {
        out[5] = scale_i8(op.vx, vmax);
        out[6] = scale_i8(op.vy, vmax);
        if (dist > 0) {
            i64 rvx = me.vx - op.vx, rvy = me.vy - op.vy;
            out[7] = scale_i8(rdiv(rvx * dx + rvy * dy, dist), vmax);
        }
    }
    auto enc_dst = [](i64 st) -> int8_t {
        static constexpr int8_t tab[7] = {96, 48, 16, -64, -32, -127, -16};
        return (st >= 0 && st < 7) ? tab[st] : 0;
    };
    out[8] = enc_dst(md.st);
    out[9] = scale_i8(ilen(md.x - me.x, md.y - me.y), 12000);
    out[10] = (op.alive && op.vis) ? scale_i8(ilen(md.x - op.x, md.y - op.y), 12000) : 127;
    out[11] = (md.st == D_OUT) ? scale_i8(md.left, cf.range) : 0;
    out[12] = scale_i8(dart_step_len(cf, md), cf.dart_v);

    out[13] = enc_dst(od.st);
    out[14] = (od.st != D_HAND || op.vis) ? scale_i8(ilen(od.x - me.x, od.y - me.y), 12000) : 127;
    out[15] = (op.alive && op.vis) ? scale_i8(ilen(od.x - op.x, od.y - op.y), 12000) : 127;
    out[16] = (od.st == D_OUT) ? scale_i8(od.left, cf.range) : 0;
    if (dart_flying(od.st)) {
        i64 tdx = me.x - od.x, tdy = me.y - od.y, td = ilen(tdx, tdy);
        if (td > 0 && td < 9000) {
            i64 dot = od.vx * tdx + od.vy * tdy;
            if (dot > 0) out[17] = scale_i8(9000 - td, 9000);
        }
    }
    out[18] = scale_i8(me.cd, cf.dash_cd);
    out[19] = (op.alive && op.vis) ? scale_i8(op.cd, cf.dash_cd) : 0;
    out[20] = scale_i8(me.timer, 15);
    out[21] = (op.alive && op.vis) ? scale_i8(op.timer, 15) : 0;
    auto enc_lock = [](i64 st) -> int8_t {
        if (st == S_DASH) return -64;
        if (st == S_FREE) return 0;
        if (st == S_THROW || st == S_SLASH || st == S_KICK) return 32;
        if (st == S_THROWN || st == S_SLASHED || st == S_KICKED) return 64;
        if (st == S_RECALL) return 96;
        return 127;
    };
    out[22] = enc_lock(me.st);
    out[23] = (op.alive && op.vis) ? enc_lock(op.st) : 0;

    i64 edge_d = std::min({me.x, me.y, M.width() - me.x, M.height() - me.y});
    out[26] = scale_i8(edge_d, 6000);
    i64 rem_col = (o.t < cf.col_start) ? (cf.col_start - o.t) : (cf.col_every - ((o.t - cf.col_start) % cf.col_every));
    out[27] = scale_i8(rem_col, cf.col_start);
    out[28] = scale_i8(cf.delay * cf.run_v, 2000);
    out[29] = dart_flying(od.st) ? scale_i8(cf.delay * cf.dart_v, 4000) : 0;
    out[30] = op.vis ? (op.expose > 0 ? clamp_i8(64 + scale_i8(op.expose, cf.expose) / 2) : 64) : -64;
    i64 tempo = (md.st == D_HAND ? 40 : -20) - (od.st == D_HAND ? 40 : -20) + (op.cd - me.cd) * 2;
    out[31] = clamp_i8(tempo);
}

struct BP { pid_t pid = -1; int in = -1, out = -1; std::string buf; };
static bool start_b(const char* p, BP& b) {
    int a[2], c[2]; if (pipe(a) || pipe(c)) return false;
    pid_t pid = fork();
    if (pid == 0) {
        dup2(a[0], 0); dup2(c[1], 1);
        int dn = open("/dev/null", O_WRONLY); if (dn >= 0) { dup2(dn, 2); close(dn); }
        close(a[0]); close(a[1]); close(c[0]); close(c[1]);
        execl(p, p, (char*)nullptr); _exit(127);
    }
    close(a[0]); close(c[1]); b.pid = pid; b.in = a[1]; b.out = c[0]; return true;
}
static bool write_s(int fd, const std::string& s) {
    const char* p = s.data(); size_t r = s.size();
    while (r > 0) { ssize_t n = write(fd, p, r); if (n <= 0) return false; p += n; r -= size_t(n); }
    return true;
}
static bool read_ln(BP& b, std::string& out, int ms) {
    out.clear();
    while (true) {
        auto pos = b.buf.find('\n');
        if (pos != std::string::npos) {
            out = b.buf.substr(0, pos);
            if (!out.empty() && out.back() == '\r') out.pop_back();
            b.buf.erase(0, pos + 1);
            return true;
        }
        struct pollfd pfd{b.out, POLLIN, 0};
        if (poll(&pfd, 1, ms) <= 0) return false;
        char t[512]; ssize_t n = read(b.out, t, sizeof(t));
        if (n <= 0) return false;
        b.buf.append(t, size_t(n));
    }
}

struct Sample { int8_t f[32]; float y; };

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    if (argc < 7) return 1;
    std::string map_p = argv[1], b0 = argv[2], b1 = argv[3], out_bin = argv[4];
    int ngames = std::atoi(argv[5]);
    u64 seed0 = std::stoull(argv[6]);
    bool save_samples = (argc > 7) ? (std::atoi(argv[7]) != 0) : true;

    std::ifstream ifs(map_p); std::ostringstream oss; oss << ifs.rdbuf();
    auto mp = std::make_shared<Map>();
    if (!parse_map(oss.str(), *mp).empty()) return 2;

    std::vector<Sample> all_s;
    int w0 = 0, w1 = 0, dr = 0;

    for (int gi_idx = 0; gi_idx < ngames; ++gi_idx) {
        bool sw = (gi_idx & 1) != 0;
        u64 sd = seed0 + u64(gi_idx / 2);
        Config cf; cf.mode = M_DUEL;
        Game g(cf, mp, false, sd);
        BP bs[2];
        const char* p0 = sw ? b1.c_str() : b0.c_str();
        const char* p1 = sw ? b0.c_str() : b1.c_str();
        if (!start_b(p0, bs[0]) || !start_b(p1, bs[1])) continue;

        GameInfo gis[2];
        for (int k = 0; k < 2; ++k) {
            gis[k].cfg = cf; gis[k].map = mp; gis[k].n = 2; gis[k].seat = k;
            for (int i = 0; i < 2; ++i) { gis[k].team[i] = g.p[i].team; gis[k].spx[i] = g.spx[i]; gis[k].spy[i] = g.spy[i]; }
            gis[k].step_ms = 10; gis[k].first_ms = 1000;
            write_s(bs[k].in, protocol_header(gis[k]));
        }

        std::vector<std::array<int8_t, 32>> f0, f1;
        Action acts[MAXP];
        while (!g.over) {
            for (int k = 0; k < 2; ++k) {
                Obs ob = g.observe(k);
                if (save_samples) {
                    std::array<int8_t, 32> ft{};
                    extract_32d(gis[k], ob, ft.data());
                    if (k == 0) f0.push_back(ft); else f1.push_back(ft);
                }
                write_s(bs[k].in, protocol_step(ob));
                std::string ln;
                if (read_ln(bs[k], ln, g.t == 0 ? 5000 : 1000)) acts[k] = parse_action(ln, cf);
                else { acts[k] = Action{}; acts[k].ok = false; g.retire(k); }
            }
            g.step(acts);
        }
        for (int k = 0; k < 2; ++k) {
            close(bs[k].in); close(bs[k].out);
            kill(bs[k].pid, SIGKILL); waitpid(bs[k].pid, nullptr, 0);
        }

        int orig_w = -1;
        if (g.winner == 0) orig_w = sw ? 1 : 0;
        else if (g.winner == 1) orig_w = sw ? 0 : 1;
        if (orig_w == 0) w0++; else if (orig_w == 1) w1++; else dr++;

        if (save_samples && g.winner >= 0) {
            size_t T = f0.size();
            float z0 = (g.winner == 0) ? 1.0f : -1.0f;
            for (size_t t = 0; t < T; ++t) {
                float dec = std::pow(0.985f, float(T - 1 - t));
                Sample s0{}, s1{};
                std::memcpy(s0.f, f0[t].data(), 32); s0.y = z0 * dec;
                std::memcpy(s1.f, f1[t].data(), 32); s1.y = -z0 * dec;
                all_s.push_back(s0); all_s.push_back(s1);
            }
        }
    }

    if (save_samples && !all_s.empty()) {
        FILE* fp = std::fopen(out_bin.c_str(), "wb");
        if (fp) {
            const char magic[4] = {'N','S','V','3'};
            uint16_t ver = 1, dim = 32;
            float gamma = 0.985f;
            uint32_t cnt = (uint32_t)all_s.size();
            std::fwrite(magic, 1, 4, fp);
            std::fwrite(&ver, 2, 1, fp);
            std::fwrite(&dim, 2, 1, fp);
            std::fwrite(&gamma, 4, 1, fp);
            std::fwrite(&cnt, 4, 1, fp);
            for (const auto& s : all_s) {
                std::fwrite(s.f, 1, 32, fp);
                std::fwrite(&s.y, 4, 1, fp);
            }
            std::fclose(fp);
        }
    }
    printf("{\"w0\":%d,\"w1\":%d,\"d\":%d,\"samples\":%zu}\n", w0, w1, dr, all_s.size());
    return 0;
}
EOF
g++ -std=c++17 -O3 -Iwork/repo/boomerang/workspace work/cloud_sampler.cpp -o work/cloud_sampler

echo "=== [4/4] Running 4-thread parallel MIT matchups (mode=${MODE}, games=${GAMES_PER_SHARD}) ==="
python3 - << 'PYEOF'
import os, json, glob, subprocess, concurrent.futures

mode = os.environ["MODE"]
games_total = int(os.environ["GAMES_PER_SHARD"])
wave_id = int(os.environ["WAVE_ID"])
shard = int(os.environ["SHARD"])
base_seed = int(os.environ["BASE_SEED"])

maps = sorted(glob.glob("work/maps/*.txt"))
pairs = [
    ("astra", "fable"), ("astra", "opus"), ("astra", "sol"), ("astra", "carbon"),
    ("astra", "hydrogen"), ("fable", "opus"), ("fable", "sol"), ("fable", "hydrogen"),
    ("opus", "sol"), ("opus", "hydrogen"), ("sol", "hydrogen"), ("fable", "carbon"),
    ("grok", "glm"), ("grok", "deepseek"), ("astra", "grok"), ("fable", "glm")
]

save_s = "1" if mode == "nnue_sample" else "0"
tasks = []
n_tasks = 24
g_per_task = max(2, games_total // n_tasks)
for idx in range(n_tasks):
    p = pairs[(idx + wave_id * 3 + shard) % len(pairs)]
    m = maps[(idx + shard) % len(maps)]
    out_b = f"work/t_{idx}.bin"
    sd = base_seed + idx * 17
    tasks.append((idx, p[0], p[1], m, out_b, g_per_task, sd))

def run_one(t):
    idx, b0, b1, m, out_b, ng, sd = t
    out = subprocess.check_output(
        ["./work/cloud_sampler", m, f"work/bots_bin/{b0}", f"work/bots_bin/{b1}", out_b, str(ng), str(sd), save_s],
        text=True
    ).strip()
    r = json.loads(out)
    r.update({"b0": b0, "b1": b1, "map": os.path.basename(m), "bin": out_b})
    return r

results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    for r in ex.map(run_one, tasks):
        results.append(r)

# Merge binary samples if nnue_sample
total_samples = 0
if mode == "nnue_sample":
    merged_path = f"out_pkg/mit_samples_w{wave_id}_s{shard}.bin"
    import struct
    payloads = []
    for r in results:
        if os.path.exists(r["bin"]):
            with open(r["bin"], "rb") as f:
                hdr = f.read(16)
                if len(hdr) == 16 and hdr[:4] == b"NSV3":
                    cnt = struct.unpack("<I", hdr[12:16])[0]
                    payloads.append(f.read(cnt * 36))
                    total_samples += cnt
    with open(merged_path, "wb") as f:
        f.write(struct.pack("<4sHHfI", b"NSV3", 1, 32, 0.985, total_samples))
        for p in payloads:
            f.write(p)
    subprocess.check_call(["gzip", "-6", "-f", merged_path])

summary = {
    "mode": mode, "wave_id": wave_id, "shard": shard,
    "games_run": sum(r["w0"] + r["w1"] + r["d"] for r in results),
    "total_samples": total_samples,
    "matchups": [{k: r[k] for k in ("b0", "b1", "map", "w0", "w1", "d", "samples")} for r in results]
}
with open(f"out_pkg/summary_w{wave_id}_s{shard}.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"SHARD DONE: games={summary['games_run']}, samples={total_samples}")
PYEOF
(
  cd out_pkg
  if [[ -f "mit_samples_w${WAVE_ID}_s${SHARD}.bin.gz" ]]; then
    sha256sum "mit_samples_w${WAVE_ID}_s${SHARD}.bin.gz" > "mit_samples_w${WAVE_ID}_s${SHARD}.sha256"
  fi
)
ls -lh out_pkg/
