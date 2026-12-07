import pickle, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [1, 2, 3]
SCEN = ["stable", "churn", "mass"]
SCEN_NAME = {"stable": "Эксп. 1: стабильная сеть", "churn": "Эксп. 2: сеть с churn", "mass": "Эксп. 3: массовый отказ 7 %"}
ALGO = ["chord", "pingpong"]
ALGO_NAME = {"chord": "Chord", "pingpong": "Ping-pong"}
COL = {"chord": "#2a6fbb", "pingpong": "#d9822b"}
OUT = "figs/"
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 130})

R = {(a, s, sd): pickle.load(open(f"results/res_{a}_{s}_{sd}.pkl", "rb")) for a in ALGO for s in SCEN for sd in SEEDS}
A = {k: np.array(v["req"]) for k, v in R.items()}

def windows(a, t_end=1800, w=60, step=10):
    ts = np.arange(w, t_end + 1, step)
    succ = []; lat = []; hops = []; msgs = []
    for te in ts:
        m = (a[:, 0] >= te - w) & (a[:, 0] < te)
        ok = m & (a[:, 1] == 1)
        succ.append(a[m, 1].mean() if m.any() else np.nan)
        lat.append(a[ok, 3].mean() if ok.any() else np.nan)
        hops.append(a[ok, 2].mean() if ok.any() else np.nan)
        msgs.append(a[ok, 4].mean() if ok.any() else np.nan)
    return ts, np.array(succ), np.array(lat), np.array(hops), np.array(msgs)

def recovery(a, t_ev, horizon=500):
    ts, su, la, _, _ = windows(a, w=60)
    pre = (ts - 60 >= 120) & (ts <= t_ev)
    b_su = np.nanmean(su[pre]); b_la = np.nanmean(la[pre])
    post = (ts > t_ev) & (ts <= t_ev + horizon)
    good = (su >= b_su - 0.01) & (la <= 1.1 * b_la)
    bad = [i for i in np.where(post)[0] if not good[i]]
    min_su = np.nanmin(su[post]); max_la = np.nanmax(la[post])
    rec = 0.0 if not bad else max(0.0, float(ts[bad[-1]] - 30 - t_ev))
    return rec, b_su, b_la, min_su, max_la

summary = {}
for a in ALGO:
    for s in SCEN:
        per = []
        for sd in SEEDS:
            x = A[(a, s, sd)]; ok = x[:, 1] == 1
            mt = np.array(R[(a, s, sd)]["maint"])
            st = np.array(R[(a, s, sd)]["state"])
            d = dict(succ=100 * x[:, 1].mean(),
                     hops=x[ok, 2].mean(), hops_sd=x[ok, 2].std(),
                     lat=x[ok, 3].mean(), lat_sd=x[ok, 3].std(),
                     lat_p50=np.percentile(x[ok, 3], 50), lat_p95=np.percentile(x[ok, 3], 95), lat_p99=np.percentile(x[ok, 3], 99),
                     msgs=x[ok, 4].mean(), msgs_sd=x[ok, 4].std(),
                     maint=mt[:, 1].sum() / (mt[:, 2] * 30).sum(),
                     state=st[:, 1].mean())
            per.append(d)
        summary[(a, s)] = {k: (float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per]))) for k in per[0]}
        te = R[(a, s, 1)]["mass_t"]
        if te:
            P = np.concatenate([A[(a, s, sd)] for sd in SEEDS])
            rec, bs, bl, ms, ml = recovery(P, te)
            summary[(a, s)].update(rec=(rec, 0.0), base_su=(100 * bs, 0.0), base_lat=(bl, 0.0), min_su=(100 * ms, 0.0), max_lat=(ml, 0.0))

json.dump({f"{a}|{s}": v for (a, s), v in summary.items()}, open("results/summary.json", "w"), ensure_ascii=False, indent=1)
for k, v in summary.items():
    print(k, {m: round(x[0], 3) for m, x in v.items()}, {m: round(x[1], 3) for m, x in v.items() if m in ("succ", "rec")})

def bars(ax, metric, scen, title, ylabel, log=False):
    for i, a in enumerate(ALGO):
        m, sd = summary[(a, scen)][metric]
        ax.bar(i, m, yerr=sd, color=COL[a], capsize=4, width=0.6)
        ax.text(i, m * (1.05 if not log else 1.2), f"{m:.3g}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels([ALGO_NAME[a] for a in ALGO])
    ax.set_title(title); ax.set_ylabel(ylabel)
    if log: ax.set_yscale("log")

fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
bars(ax[0], "hops", "stable", "Хопы (среднее)", "число пересылок")
bars(ax[1], "lat", "stable", "Задержка поиска", "с")
bars(ax[2], "state", "stable", "Размер таблицы маршрутизации", "записей на узел")
bars(ax[3], "msgs", "stable", "Сообщений на поиск", "сообщений (лог. шкала)", log=True)
fig.suptitle("Эксперимент 1: стабильная сеть (среднее ± ст. откл. по 3 запускам)", y=1.02)
fig.tight_layout(); fig.savefig(OUT + "fig1_exp1_bars.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
for j, s in enumerate(SCEN):
    for a in ALGO:
        h = np.concatenate([A[(a, s, sd)][A[(a, s, sd)][:, 1] == 1, 2] for sd in SEEDS]).astype(int)
        bins = np.arange(0, 12) - 0.5
        cnt, _ = np.histogram(h, bins=bins)
        off = -0.2 if a == "chord" else 0.2
        ax[j].bar(np.arange(0, 11) + off, 100 * cnt / cnt.sum(), width=0.4, color=COL[a], label=ALGO_NAME[a])
    ax[j].set_title(SCEN_NAME[s]); ax[j].set_xlabel("число хопов"); ax[j].set_xticks(range(0, 11))
ax[0].set_ylabel("доля успешных поисков, %"); ax[0].legend()
fig.tight_layout(); fig.savefig(OUT + "fig2_hop_hist.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
data = []; labels = []; cols = []
for s, sn in zip(SCEN, ["Эксп.1", "Эксп.2", "Эксп.3"]):
    for a in ALGO:
        x = np.concatenate([A[(a, s, sd)][A[(a, s, sd)][:, 1] == 1] for sd in SEEDS])
        data.append(x[:, 3]); labels.append(f"{sn}\n{ALGO_NAME[a]}"); cols.append(COL[a])
bp = ax[0].boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
for p, c in zip(bp["boxes"], cols): p.set_facecolor(c); p.set_alpha(0.7)
ax[0].set_ylabel("задержка поиска, с"); ax[0].set_title("Распределение задержки (без выбросов)")
data = []
for s in SCEN:
    for a in ALGO:
        x = np.concatenate([A[(a, s, sd)][A[(a, s, sd)][:, 1] == 1] for sd in SEEDS])
        data.append(x[:, 4])
bp = ax[1].boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
for p, c in zip(bp["boxes"], cols): p.set_facecolor(c); p.set_alpha(0.7)
ax[1].set_yscale("log"); ax[1].set_ylabel("сообщений на поиск"); ax[1].set_title("Распределение трафика на поиск (лог. шкала)")
fig.tight_layout(); fig.savefig(OUT + "fig3_boxplots.png", bbox_inches="tight"); plt.close(fig)

def timeseries(scen, fname, title):
    fig, ax = plt.subplots(2, 2, figsize=(13, 6.4), sharex=True)
    for a in ALGO:
        W = [windows(A[(a, scen, sd)]) for sd in SEEDS]
        ts = W[0][0]
        for k, (idx, yl) in enumerate([(1, "доля успешных поисков, %"), (2, "задержка, с"), (3, "хопы"), (4, "сообщений на поиск")]):
            y = np.nanmean([w[idx] for w in W], axis=0)
            y = y * 100 if idx == 1 else y
            ax.flat[k].plot(ts, y, color=COL[a], label=ALGO_NAME[a])
            ax.flat[k].set_ylabel(yl)
    ax.flat[3].set_yscale("log")
    te = MASS = R[("chord", scen, 1)]["mass_t"]
    for x in ax.flat:
        if te: x.axvline(te, color="red", ls="--", lw=1, label="массовый отказ 7 %" if x is ax.flat[0] else None)
    for x in ax[1]: x.set_xlabel("время моделирования, с")
    ax.flat[0].legend(); ax.flat[0].set_ylim(90, 100.5)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(OUT + fname, bbox_inches="tight"); plt.close(fig)

timeseries("churn", "fig4_exp2_time.png", "Эксперимент 2: churn (скользящее окно 60 с, среднее по 3 запускам)")
timeseries("mass", "fig5_exp3_time.png", "Эксперимент 3: массовый отказ 7 % узлов в t = 900 с")
timeseries("stable", "fig4a_exp1_time.png", "Эксперимент 1: стабильная сеть (скользящее окно 60 с)")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), sharey=True)
for j, s in enumerate(SCEN):
    for a in ALGO:
        M_ = np.array([[m / (n * 30) for t, m, n in R[(a, s, sd)]["maint"]] for sd in SEEDS]).mean(axis=0)
        ts = [t for t, m, n in R[(a, s, 1)]["maint"]]
        ax[j].plot(ts, M_, color=COL[a], label=ALGO_NAME[a], marker="o", ms=3)
    te = R[("chord", s, 1)]["mass_t"]
    if te: ax[j].axvline(te, color="red", ls="--", lw=1)
    ax[j].set_title(SCEN_NAME[s]); ax[j].set_xlabel("время, с")
ax[0].set_ylabel("служебных сообщений / узел / с"); ax[0].legend()
fig.tight_layout(); fig.savefig(OUT + "fig6_maint_time.png", bbox_inches="tight"); plt.close(fig)

for scen, fname in [("churn", "fig7_exp2_bars.png"), ("mass", "fig8_exp3_bars.png")]:
    fig, ax = plt.subplots(2, 3, figsize=(11.5, 6.6)); ax = ax.flatten()
    bars(ax[0], "hops", scen, "Хопы", "число пересылок")
    bars(ax[1], "lat", scen, "Задержка", "с")
    bars(ax[2], "msgs", scen, "Сообщений на поиск", "лог. шкала", log=True)
    bars(ax[3], "succ", scen, "Доля успешных поисков", "%")
    ax[3].set_ylim(95, 100.5)
    bars(ax[4], "maint", scen, "Стоимость поддержки", "сообщ./узел/с")
    bars(ax[5], "rec", scen, "Время восстановления", "с")
    fig.suptitle(SCEN_NAME[scen] + " (среднее ± ст. откл. по 3 запускам)", y=1.0)
    fig.tight_layout(); fig.savefig(OUT + fname, bbox_inches="tight"); plt.close(fig)
print("ok")
