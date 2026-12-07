import bisect, heapq, math, random, sys, pickle
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, breadth_first_order

N0 = 1200
FAIL_PCT = 7
N_REQ = 16650
T_SIM = 1800.0
LIFETIME = 600.0
REJOIN_MEAN = 5.0
LOOKUP_TIMEOUT = 5.0
RPC_TIMEOUT = 0.5
MASS_T = {"stable": None, "churn": 600.0, "mass": 900.0}
M = 20
SUCC_R = 8
STAB_PERIOD = 10.0
FIXF_PERIOD = 10.0
TTL = 7
OUT_DEG = 2
PING_PERIOD = 30.0
TARGET_DEG = 4
MAX_DEG = 8

RING = 1 << M

def lat_fn(coords, a, b):
    dx = coords[a][0] - coords[b][0]
    dy = coords[a][1] - coords[b][1]
    return 0.005 + 0.1 * math.hypot(dx, dy)

def between_oo(x, a, b):
    if a < b:
        return a < x < b
    return x > a or x < b

def between_oc(x, a, b):
    if a < b:
        return a < x <= b
    return x > a or x <= b

class Base:
    def __init__(self, scenario, seed):
        self.rng = random.Random(seed)
        self.nprng = np.random.default_rng(seed)
        self.scenario = scenario
        self.events = []
        self.seq = 0
        self.ids = []; self.alive = []; self.coords = []
        self.alive_sorted = []
        self.alive_list = []
        self.pos_in_list = {}
        self.maint_msgs = 0
        self.maint_log = []
        self.state_log = []
        self.req = []
        self.mass_done = False

    def push(self, t, kind, payload=None):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, payload))

    def new_slot(self):
        while True:
            i = self.rng.randrange(RING)
            if i not in self.id_set:
                break
        self.id_set.add(i)
        s = len(self.ids)
        self.ids.append(i); self.alive.append(True)
        self.coords.append((self.rng.random(), self.rng.random()))
        return s

    def mark_alive(self, s):
        bisect.insort(self.alive_sorted, (self.ids[s], s))
        self.pos_in_list[s] = len(self.alive_list)
        self.alive_list.append(s)

    def mark_dead(self, s):
        self.alive[s] = False
        k = bisect.bisect_left(self.alive_sorted, (self.ids[s], s))
        self.alive_sorted.pop(k)
        p = self.pos_in_list.pop(s)
        last = self.alive_list.pop()
        if last != s:
            self.alive_list[p] = last
            self.pos_in_list[last] = p

    def true_owner(self, key):
        k = bisect.bisect_left(self.alive_sorted, (key, -1))
        if k == len(self.alive_sorted):
            k = 0
        return self.alive_sorted[k][1]

    def rand_alive(self):
        return self.alive_list[self.rng.randrange(len(self.alive_list))]

    def run(self):
        self.setup()
        if self.scenario == "churn":
            for s in list(self.alive_list):
                self.push(self.rng.expovariate(1 / LIFETIME), "leave", s)
        if MASS_T[self.scenario] is not None:
            self.push(MASS_T[self.scenario], "mass")
        times = sorted(self.rng.uniform(0, T_SIM) for _ in range(N_REQ))
        for t in times:
            self.push(t, "req")
        t = 30.0
        while t <= T_SIM:
            self.push(t, "sample"); t += 30.0
        self.win_start_msgs = 0
        while self.events:
            t, _, kind, p = heapq.heappop(self.events)
            if t > T_SIM:
                break
            self.now = t
            if kind == "req":
                self.on_request(t)
            elif kind == "leave":
                if self.alive[p]:
                    self.on_leave(p, t)
            elif kind == "join":
                self.on_join(t)
            elif kind == "mass":
                self.on_mass(t)
            elif kind == "sample":
                self.maint_log.append((t, self.maint_msgs - self.win_start_msgs, len(self.alive_list)))
                self.win_start_msgs = self.maint_msgs
                self.state_log.append((t, self.avg_state()))
            else:
                self.on_tick(kind, p, t)
        return self.result()

    def on_leave(self, s, t):
        self.mark_dead(s)
        self.after_leave(s, t)
        if self.scenario == "churn":
            self.push(t + self.rng.expovariate(1 / REJOIN_MEAN), "join")

    def on_mass(self, t):
        n_kill = round(N0 * FAIL_PCT / 100)
        victims = self.rng.sample(self.alive_list, n_kill)
        for s in victims:
            self.mark_dead(s)
            self.after_leave(s, t)
        self.mass_t = t

    def on_join(self, t):
        s = self.new_slot()
        self.mark_alive(s)
        self.after_join(s, t)
        if self.scenario == "churn":
            self.push(t + self.rng.expovariate(1 / LIFETIME), "leave", s)

    def result(self):
        return dict(req=self.req, maint=self.maint_log, state=self.state_log,
                    mass_t=MASS_T[self.scenario])

class Chord(Base):
    def setup(self):
        self.id_set = set()
        self.succ = []; self.fing = []; self.pred = []
        for _ in range(N0):
            s = self.new_slot(); self.mark_alive(s)
            self.succ.append([]); self.fing.append([None] * M); self.pred.append(None)
        n = len(self.alive_sorted)
        for k, (i, s) in enumerate(self.alive_sorted):
            self.succ[s] = [self.alive_sorted[(k + j) % n][1] for j in range(1, SUCC_R + 1)]
            self.pred[s] = self.alive_sorted[(k - 1) % n][1]
            self.fing[s] = [self.true_owner((i + (1 << b)) % RING) for b in range(M)]
        for s in list(self.alive_list):
            self.push(self.rng.uniform(0, STAB_PERIOD), "stab", s)
            self.push(self.rng.uniform(0, FIXF_PERIOD), "fixf", (s, 0))

    def d(self, a, b):
        return lat_fn(self.coords, a, b)

    def route(self, src, key, deadline=LOOKUP_TIMEOUT):
        ids = self.ids; alive = self.alive
        cur = src; hops = 0; msgs = 0; lat = 0.0
        for _ in range(4 * M):
            if lat > deadline:
                return None, hops, msgs, lat
            sl = self.succ[cur]
            while sl and not alive[sl[0]]:
                sl.pop(0); msgs += 1; lat += RPC_TIMEOUT
            if not sl:
                return None, hops, msgs, lat
            s = sl[0]
            pr = self.pred[cur]
            if pr is not None and alive[pr] and between_oc(key, ids[pr], ids[cur]):
                owner = cur
                if cur == src:
                    return owner, hops, msgs, lat
                msgs += 1; lat += self.d(cur, src)
                return owner, hops, msgs, lat
            if between_oc(key, ids[cur], ids[s]):
                hops += 1; msgs += 1; lat += self.d(cur, s)
                msgs += 1; lat += self.d(s, src)
                return s, hops, msgs, lat
            nxt = None
            cands = {c for c in self.fing[cur] if c is not None} | set(sl)
            cands = [c for c in cands if c != cur and between_oo(ids[c], ids[cur], key)]
            cands.sort(key=lambda c: (key - ids[c]) % RING)
            for c in cands:
                if alive[c]:
                    nxt = c; break
                msgs += 1; lat += RPC_TIMEOUT
                self.forget(cur, c)
            if nxt is None:
                nxt = s
            hops += 1; msgs += 1; lat += self.d(cur, nxt)
            cur = nxt
        return None, hops, msgs, lat

    def forget(self, n, c):
        f = self.fing[n]
        for i in range(M):
            if f[i] == c:
                f[i] = None
        if c in self.succ[n]:
            self.succ[n].remove(c)
        if self.pred[n] == c:
            self.pred[n] = None

    def on_request(self, t):
        src = self.rand_alive()
        key = self.rng.randrange(RING)
        true = self.true_owner(key)
        owner, hops, msgs, lat = self.route(src, key)
        ok = (owner == true) and lat <= LOOKUP_TIMEOUT
        self.req.append((t, int(ok), hops, lat, msgs))

    def after_leave(self, s, t):
        pass

    def after_join(self, s, t):
        while len(self.succ) <= s:
            self.succ.append([]); self.fing.append([None] * M); self.pred.append(None)
        b = self.rand_alive()
        while b == s:
            b = self.rand_alive()
        owner, hops, msgs, lat = self.route(b, self.ids[s])
        self.maint_msgs += msgs + 1
        if owner is None or not self.alive[owner]:
            owner = self.true_owner(self.ids[s])
            if owner == s:
                owner = self.alive_sorted[(bisect.bisect_left(self.alive_sorted, (self.ids[s], s)) + 1) % len(self.alive_sorted)][1]
        self.succ[s] = ([owner] + [x for x in self.succ[owner] if self.alive[x] and x != s])[:SUCC_R]
        self.pred[s] = None
        self.fing[s] = list(self.fing[owner])
        self.maint_msgs += 4
        self.push(t + self.rng.uniform(0, STAB_PERIOD), "stab", s)
        self.push(t + self.rng.uniform(0, FIXF_PERIOD), "fixf", (s, 0))

    def on_tick(self, kind, p, t):
        if kind == "stab":
            n = p
            if not self.alive[n]:
                return
            self.stabilize(n)
            self.push(t + STAB_PERIOD, "stab", n)
        elif kind == "fixf":
            n, i = p
            if not self.alive[n]:
                return
            key = (self.ids[n] + (1 << i)) % RING
            owner, hops, msgs, lat = self.route(n, key)
            self.maint_msgs += msgs
            if owner is not None and self.alive[owner]:
                self.fing[n][i] = owner
            self.push(t + FIXF_PERIOD, "fixf", (n, (i + 1) % M))

    def stabilize(self, n):
        alive = self.alive; ids = self.ids
        msgs = 0
        sl = self.succ[n]
        while sl and not alive[sl[0]]:
            sl.pop(0); msgs += 1
        if not sl:
            b = self.rand_alive()
            if b == n:
                self.maint_msgs += msgs; return
            owner, h, m_, l = self.route(b, (ids[n] + 1) % RING)
            msgs += m_
            if owner is None:
                self.maint_msgs += msgs; return
            sl = self.succ[n] = [owner]
        s = sl[0]
        msgs += 2
        p = self.pred[s]
        if p is not None and alive[p] and p != n and between_oo(ids[p], ids[n], ids[s]):
            s = p; msgs += 2
        lst = [s] + [x for x in self.succ[s] if alive[x] and x != n and x != s]
        self.succ[n] = lst[:SUCC_R]
        msgs += 1
        ps = self.pred[s]
        if ps is None or not alive[ps] or between_oo(ids[n], ids[ps], ids[s]):
            self.pred[s] = n
        msgs += 2
        if self.pred[n] is not None and not alive[self.pred[n]]:
            self.pred[n] = None
        self.maint_msgs += msgs

    def avg_state(self):
        tot = 0
        for s in self.alive_list:
            e = set(x for x in self.fing[s] if x is not None) | set(self.succ[s])
            if self.pred[s] is not None:
                e.add(self.pred[s])
            e.discard(s)
            tot += len(e)
        return tot / len(self.alive_list)

class PingPong(Base):
    def setup(self):
        self.id_set = set()
        self.adj = []
        for _ in range(N0):
            s = self.new_slot(); self.mark_alive(s); self.adj.append(set())
        for s in range(N0):
            for _ in range(OUT_DEG):
                self.connect(s, self.rand_alive_other(s))
        A = self.build_csr(full=True)
        from scipy.sparse.csgraph import connected_components
        nc, lab = connected_components(A, directed=False)
        if nc > 1:
            reps = [int(np.where(lab == c)[0][0]) for c in range(nc)]
            for a, b in zip(reps[:-1], reps[1:]):
                self.connect(a, b)
        for s in list(self.alive_list):
            self.push(self.rng.uniform(0, PING_PERIOD), "ping", s)
        self.dirty = True
        self.cache = None

    def rand_alive_other(self, s):
        for _ in range(20):
            b = self.rand_alive()
            if b != s and len(self.adj[b]) < MAX_DEG:
                return b
        while True:
            b = self.rand_alive()
            if b != s:
                return b

    def connect(self, a, b):
        self.adj[a].add(b); self.adj[b].add(a); self.dirty = True

    def build_csr(self, full=False):
        rows = []; cols = []
        for a in self.alive_list:
            for b in self.adj[a]:
                if self.alive[b]:
                    rows.append(a); cols.append(b)
        n = len(self.ids)
        r = np.array(rows, dtype=np.int64); c = np.array(cols, dtype=np.int64)
        co = np.array(self.coords)
        w = 0.005 + 0.1 * np.hypot(co[r, 0] - co[c, 0], co[r, 1] - co[c, 1]) if len(r) else np.array([])
        return csr_matrix((w, (r, c)), shape=(n, n))

    def on_request(self, t):
        if self.dirty or self.cache is None or len(self.ids) != self.cache[0].shape[0]:
            W = self.build_csr()
            deg_all = np.array([len(a) for a in self.adj], dtype=np.int64)
            alive_arr = np.array(self.alive)
            self.cache = (W, deg_all, alive_arr)
            self.dirty = False
        W, deg_all, alive_arr = self.cache
        src = self.rand_alive()
        key = self.rng.randrange(RING)
        owner = self.true_owner(key)
        if owner == src:
            self.req.append((t, 1, 0, 0.0, 0)); return
        order, pred_bfs = breadth_first_order(W, src, directed=False, return_predecessors=True)
        depth = np.full(W.shape[0], -1, dtype=np.int64)
        depth[src] = 0
        for v in order[1:]:
            depth[v] = depth[pred_bfs[v]] + 1
        reached = (depth >= 0) & (depth < TTL) & alive_arr
        msgs = int(deg_all[reached].sum()) - (int(reached.sum()) - 1)
        dist = dijkstra(W, directed=False, indices=src)
        dh = depth[owner]
        if dh < 0 or dh > TTL:
            self.req.append((t, 0, 0, LOOKUP_TIMEOUT, msgs)); return
        lat = 2 * dist[owner]
        ok = lat <= LOOKUP_TIMEOUT
        self.req.append((t, int(ok), int(dh), float(lat), msgs + int(dh)))

    def after_leave(self, s, t):
        self.dirty = True

    def after_join(self, s, t):
        self.adj.append(set()) if len(self.adj) <= s else None
        for _ in range(OUT_DEG):
            b = self.rand_alive_other(s)
            self.connect(s, b)
            self.maint_msgs += 3
        self.push(t + self.rng.uniform(0, PING_PERIOD), "ping", s)
        self.dirty = True

    def on_tick(self, kind, p, t):
        n = p
        if not self.alive[n]:
            return
        dead = [b for b in self.adj[n] if not self.alive[b]]
        self.maint_msgs += 2 * len(self.adj[n]) - len(dead)
        for b in dead:
            self.adj[n].discard(b); self.adj[b].discard(n)
            if len(self.adj[n]) < TARGET_DEG:
                nb = self.rand_alive_other(n)
                self.connect(n, nb); self.maint_msgs += 3
        if dead:
            self.dirty = True
        self.push(t + PING_PERIOD, "ping", n)

    def avg_state(self):
        return sum(len(self.adj[s]) for s in self.alive_list) / len(self.alive_list)

def run_one(algo, scenario, seed):
    sim = (Chord if algo == "chord" else PingPong)(scenario, seed)
    return sim.run()

if __name__ == "__main__":
    import time, os

    if len(sys.argv) >= 4 and not sys.argv[0].endswith("ipykernel_launcher.py"):
        runs = [(sys.argv[1], sys.argv[2], int(sys.argv[3]))]
    else:
        runs = [(a, sc, sd) for sd in (1, 2, 3) for a in ("chord", "pingpong") for sc in ("stable", "churn", "mass")]

    os.makedirs("results", exist_ok=True)
    for algo, scen, seed in runs:
        t0 = time.time()
        r = run_one(algo, scen, seed)
        a = np.array(r["req"])
        ok = a[:, 1] == 1
        print(algo, scen, seed, "time %.1f" % (time.time() - t0), "succ %.3f" % a[:, 1].mean(),
              "hops %.2f" % a[ok, 2].mean(), "lat %.3f" % a[ok, 3].mean(),
              "msgs %.1f" % a[ok, 4].mean())
        pickle.dump(r, open(f"results/res_{algo}_{scen}_{seed}.pkl", "wb"))
