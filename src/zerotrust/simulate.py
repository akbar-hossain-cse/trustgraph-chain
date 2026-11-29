"""Lateral-movement simulation for RQ3: perimeter vs rule-based vs risk-driven zero trust.

UNSW-NB15 has no lateral movement, so the attacker's movement is simulated on the
host graph learned from benign training traffic. Detector outputs are NOT simulated:
alerts are drawn from each detector's real test-set scores (attack flows for the
attacker, benign flows, with their real endpoints, for legitimate traffic).

Policies
  perimeter   : flat internal network, everything reachable
  rule_based  : static least-privilege segmentation (only host pairs seen in benign training traffic)
  risk_driven : rule_based + dynamic graded containment driven by a per-host risk score
                (EMA of detector alerts), thresholds calibrated on validation benign traffic
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.eval.threshold import best_threshold
from src.features.load_data import load_config

MODELS = ["rf_snap", "static_gnn", "tgnn", "static_gnn_adv", "tgnn_adv"]
P0 = dict(T=40, episodes=300, nb=150, p_succ=0.6, stepup_mult=0.25, topk=3, lam=0.5,
          budgets=(0.01, 0.002, 0.0005), cal_episodes=60)


def load_graph():
    blob = torch.load("data/processed/snapshots.pt", weights_only=False)
    snaps = sorted(blob["snapshots"], key=lambda g: g["t"])

    def cat(split):
        gs = [g for g in snaps if g["split"] == split]
        return (np.concatenate([g["edge_index"].numpy() for g in gs], axis=1),
                np.concatenate([g["y"].numpy() for g in gs]))
    return blob["meta"]["hosts"], cat("train"), cat("val"), cat("test")


def build_context(hosts, tr, P):
    n = len(hosts)
    ei, y = tr
    b = ei[:, y == 0]
    allowed = np.zeros((n, n), bool)
    allowed[b[0], b[1]] = True
    cnt = np.zeros((n, n))
    np.add.at(cnt, (b[0], b[1]), 1)
    cnt = cnt + cnt.T
    np.fill_diagonal(cnt, 0)
    topk = np.zeros((n, n), bool)
    for h in range(n):
        order = np.argsort(-cnt[h])[:P["topk"]]
        topk[h, order[cnt[h, order] > 0]] = True
    topk |= topk.T
    seen = allowed.any(0) | allowed.any(1)
    ext = np.array([h.startswith("175.45.176.") for h in hosts])
    internal = np.where(seen & ~ext)[0]
    clients = np.array([i for i in internal if hosts[i].startswith("59.166.")], dtype=int)
    starts = clients if len(clients) else internal
    return dict(n=n, allowed=allowed, topk=topk, internal=internal, starts=starts)


def det_from(split, alert):
    ei, y = split
    return dict(bsrc=ei[0][y == 0], bdst=ei[1][y == 0], balert=alert[y == 0], atk=alert[y == 1])


def make_det(name, va, te):
    v = np.load(f"results/preds/{name}_val.npz")
    t = np.load(f"results/preds/{name}_test.npz")
    if not (np.array_equal(t["y"], te[1]) and np.array_equal(v["y"], va[1])):
        return None                       # prediction order does not match the snapshots
    thr = best_threshold(v["y"], v["p"])
    return det_from(te, t["p"] >= thr), det_from(va, v["p"] >= thr), thr


def evasive_alerts(name, level, thr):
    """Attack-flow alerts under an evasion level, using the detector's own validation threshold."""
    key = f"{'rf' if name == 'rf_snap' else name}__{level}"
    z = np.load("results/preds/evasive_scores.npz")
    return (z[key] >= thr) if key in z.files else None


def calibrate(ctx, det, rng, P):
    """Per-host risk thresholds so that benign traffic exceeds them at most `budget` of host-steps."""
    n, rows = ctx["n"], []
    for _ in range(P["cal_episodes"]):
        R = np.zeros(n)
        for _ in range(P["T"]):
            i = rng.integers(0, len(det["bsrc"]), P["nb"])
            s, d, al = det["bsrc"][i], det["bdst"][i], det["balert"][i]
            al = al & ctx["allowed"][s, d]
            a = np.zeros(n)
            np.add.at(a, s[al], 1)
            np.add.at(a, d[al], 1)
            R = P["lam"] * R + a
            rows.append(R.copy())
    Rm = np.array(rows)
    tau = np.stack([np.quantile(Rm, 1 - b, axis=0) for b in P["budgets"]], axis=1)
    tau[:, 1] = np.maximum(tau[:, 1], tau[:, 0])
    tau[:, 2] = np.maximum(tau[:, 2], tau[:, 1])
    return tau


def episode(policy, ctx, det, tau, rng, P, attack):
    n, allowed, topk = ctx["n"], ctx["allowed"], ctx["topk"]
    internal = ctx["internal"]
    risk = policy == "risk_driven"
    R, act, quar = np.zeros(n), np.zeros(n, int), np.zeros(n, bool)
    comp = np.zeros(n, bool)
    if attack:
        comp[rng.choice(ctx["starts"])] = True
    ben = blocked_n = step_n = 0
    t_detect = t_contain = None
    false_quar = False
    for t in range(P["T"]):
        # legitimate traffic: real benign flows with their real endpoints
        i = rng.integers(0, len(det["bsrc"]), P["nb"])
        s, d, al = det["bsrc"][i], det["bdst"][i], det["balert"][i]
        a = np.maximum(act[s], act[d])
        blocked = np.zeros(len(i), bool)
        if policy != "perimeter":
            blocked |= ~allowed[s, d]
        if risk:
            blocked |= (a == 3) | ((a == 2) & ~topk[s, d])
        stepped = (a == 1) & ~blocked if risk else np.zeros(len(i), bool)
        ben += len(i)
        blocked_n += int(blocked.sum())
        step_n += int(stepped.sum())
        seen = al & ~blocked
        alerts = np.zeros(n)
        np.add.at(alerts, s[seen], 1)
        np.add.at(alerts, d[seen], 1)
        # attacker: every compromised, free host tries one lateral move
        if attack:
            new = []
            for h in np.where(comp & ~quar)[0]:
                tgt = rng.choice(internal[internal != h])
                if policy != "perimeter" and not allowed[h, tgt]:
                    continue
                lvl = max(act[h], act[tgt]) if risk else 0
                if lvl == 3 or (lvl == 2 and not topk[h, tgt]):
                    continue
                if det["atk"][rng.integers(len(det["atk"]))]:
                    alerts[h] += 1
                    alerts[tgt] += 1
                p = P["p_succ"] * (P["stepup_mult"] if lvl == 1 else 1.0)
                if rng.random() < p:
                    new.append(tgt)
            comp[new] = True
        if risk:
            R = P["lam"] * R + alerts
            act = (R > tau[:, 0]).astype(int) + (R > tau[:, 1]) + (R > tau[:, 2])
            quar |= act == 3
            act[quar] = 3
            if not attack and quar.any():
                false_quar = True
        if attack:
            if t_detect is None and (act[comp] >= 1).any():
                t_detect = t + 1
            if t_contain is None and quar[comp].all():
                t_contain = t + 1
    return dict(compromised=int(comp.sum()) if attack else 0, t_detect=t_detect, t_contain=t_contain,
                benign=ben, blocked=blocked_n, stepped=step_n, false_quar=false_quar)


def summarise(policy, name, ctx, det, tau, P, seed):
    atk = pd.DataFrame([episode(policy, ctx, det, tau, np.random.default_rng(seed + k), P, True)
                        for k in range(P["episodes"])])
    ben = pd.DataFrame([episode(policy, ctx, det, tau, np.random.default_rng(10_000 + seed + k), P, False)
                        for k in range(P["episodes"] // 3)])
    comp = atk.compromised.to_numpy(float)
    return {"policy": policy, "detector": name,
            "hosts_compromised": f"{comp.mean():.2f} +/- {1.96 * comp.std(ddof=1) / np.sqrt(len(comp)):.2f}",
            "contained_%": round(100 * atk.t_contain.notna().mean(), 1),
            "steps_to_contain": atk.t_contain.median(),
            "steps_to_detect": atk.t_detect.median(),
            "benign_blocked_%": round(100 * ben.blocked.sum() / ben.benign.sum(), 2),
            "benign_stepup_%": round(100 * ben.stepped.sum() / ben.benign.sum(), 2),
            "episodes_false_quarantine_%": round(100 * ben.false_quar.mean(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=P0["episodes"])
    ap.add_argument("--T", type=int, default=P0["T"])
    ap.add_argument("--p-succ", type=float, default=P0["p_succ"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--level", default="clean",
                    help="clean, L3_detector, H3_matched_pad, S1_src16_a0.50 or S2_src16_a1.00")
    ap.add_argument("--budgets", type=float, nargs=3, default=list(P0["budgets"]),
                    help="false-trigger budgets for step-up, restrict, quarantine")
    a = ap.parse_args()
    P = dict(P0, episodes=a.episodes, T=a.T, p_succ=a.p_succ, budgets=tuple(a.budgets))
    seed = load_config()["seed"]

    hosts, tr, va, te = load_graph()
    ctx = build_context(hosts, tr, P)
    print(f"internal hosts {len(ctx['internal'])} | attacker start pool {len(ctx['starts'])} | "
          f"allowed directed pairs {int(ctx['allowed'].sum())} of {len(ctx['internal']) ** 2 - len(ctx['internal'])} "
          f"| T={P['T']} episodes={P['episodes']} p_succ={P['p_succ']} "
          f"| attacker level={a.level} | budgets={P['budgets']}")

    dets = {"oracle": (det_from(te, te[1] == 1), det_from(va, va[1] == 1))}
    for m in a.models:
        if not (Path(f"results/preds/{m}_test.npz").exists() and Path(f"results/preds/{m}_val.npz").exists()):
            print("skip", m, "(no predictions)")
            continue
        r = make_det(m, va, te)
        if r is None:
            print("skip", m, "(prediction order does not match snapshots)")
            continue
        dt, dv, thr = r
        if a.level != "clean":
            ea = evasive_alerts(m, a.level, thr)
            if ea is None:
                print("skip", m, f"(no evasive scores for {a.level})")
                continue
            dt = dict(dt, atk=ea)
        dets[m] = (dt, dv)

    base = dets["oracle"][0]
    rows = [summarise("perimeter", "none", ctx, base, None, P, seed),
            summarise("rule_based", "none", ctx, base, None, P, seed)]
    for name, (dt, dv) in dets.items():
        tau = calibrate(ctx, dv, np.random.default_rng(seed), P)
        rows.append(summarise("risk_driven", name, ctx, dt, tau, P, seed))
        print("done:", name, flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv(f"results/zerotrust_results_{a.level}.csv", index=False)
    cols = ["policy", "detector", "hosts_compromised", "contained_%", "steps_to_contain",
            "benign_blocked_%", "episodes_false_quarantine_%"]
    print("\n" + df[cols].to_string(index=False))


if __name__ == "__main__":
    main()