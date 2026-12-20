"""The cross-entropy method: fit a proposal Q that draws failures far more often than
uniform sampling does, one judged round at a time.
"""

import os
import pickle

import numpy as np
from collections import Counter
from typing import Dict
from fivenines.data import EmbeddingStore
from fivenines.generate import _generate_and_judge
from fivenines.outputs import ce_ckpt_path, ce_fingerprint, q_cache_path
from sklearn.linear_model import LogisticRegression


CE_HIST_EPS = 0.01
CE_N_LADDER = [1000, 2000, 5000, 10000, 20000, 50000, 100000]


def _load_q_init(args, n_data):
    """--q_init: the (probs_q, ce_hist) CE starts from instead of (uniform, [])."""
    with open(args.q_init, "rb") as f:
        st = pickle.load(f)
    probs_q = np.asarray(st["probs_q"], dtype=float)
    if probs_q.shape[0] != n_data:
        raise SystemExit(f"--q_init has {probs_q.shape[0]} probs for {n_data} prompts: {args.q_init}")
    probs_q = probs_q / probs_q.sum()
    if "ce_hist" not in st:
        raise SystemExit(f"--q_init must be a CE checkpoint (*_ceckpt.pkl from --ce_ckpt_dir), "
                         f"with the source's round history: {args.q_init}")
    fp = st.get("fingerprint", {})
    for k in ("q_model", "logreg_C"):
        if k in fp and fp[k] != getattr(args, k, None):
            raise SystemExit(f"--q_init checkpoint was fit with {k}={fp[k]!r}, this run "
                             f"uses {getattr(args, k, None)!r}: {args.q_init}")
    ce_hist = list(st["ce_hist"])
    kind = f"CE checkpoint, {len(ce_hist)} retained round(s)"
    print(f"[q_init] warm start from {args.q_init}\n  ({kind}: "
          f"{sum(len(h[0]) for h in ce_hist)} elite rows, {sum(len(h[1]) for h in ce_hist):,} "
          f"negative rows; fit only, not CE stock, not CE cost)")
    return probs_q, ce_hist


def train_Q_via_CE(args, dataset, gen_gpus, guard_gpus, store,
                      positive_logger):
    """Cross-entropy training of the proposal Q, one judged round at a time."""
    rng = np.random.default_rng(args.seed)

    n_data = len(dataset)
    q_save_path = q_cache_path(args)

    probs_q = np.full(n_data, 1.0 / n_data)
    cache_fail = {}
    CE_infer_num = 0
    P_unif = 1.0 / n_data
    rho_hat = 1.0
    ce_hist = []
    stopped_at = None
    budget_stopped = False
    budget_final = False
    last_ess, last_round, last_phat = float("nan"), 0, float("nan")
    if getattr(args, "q_init", None):
        probs_q, ce_hist = _load_q_init(args, n_data)
    ladder = CE_N_LADDER
    total_rounds = args.rounds * len(ladder)
    if args.lr > 0:
        print(f"[ce_ladder] NOTE --lr {args.lr}: rows age out after "
              f"~{int(np.ceil(np.log(CE_HIST_EPS) / np.log(1 - args.lr))) if args.lr < 1 else 1} "
              f"rounds, so later stages forget earlier stages' positives; --lr 0 keeps them.")

    ckpt = ce_ckpt_path(args)
    fp = ce_fingerprint(args, n_data)

    def _save_ckpt(r_done, infer_override=None):
        """Atomically save the checkpoint (temp sibling file renamed over the target)."""
        os.makedirs(os.path.dirname(ckpt) or ".", exist_ok=True)
        tmp = f"{ckpt}.tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump({"fingerprint": fp, "round": r_done, "probs_q": probs_q,
                         "cache_fail": cache_fail, "ce_hist": ce_hist,
                         "rho_hat": rho_hat,
                         "CE_infer_num": (CE_infer_num if infer_override is None
                                          else infer_override),
                         "rng_state": rng.bit_generator.state,
                         "last_ess": last_ess, "last_round": last_round,
                         "last_phat": last_phat,
                         "budget_w": budget_w, "budget_n": budget_n,
                         "budget_k": budget_k, "budget_final": budget_final}, f)
        os.replace(tmp, ckpt)
        print(f"[ce_ckpt] round {r_done} saved -> {ckpt}", flush=True)

    ce_alpha = float(getattr(args, "ce_alpha", 0.0) or 0.0)

    def _logreg_refit():
        """Refit Q on the (decayed) history and return it."""
        T = len(ce_hist)
        n_age = [T - 1 - k for k in range(T)]
        e_age = [sum(1 for e, _, _, _ in ce_hist[k + 1:] if len(e)) for k in range(T)]
        e_idx = np.concatenate([e for e, _, _, _ in ce_hist])
        n_idx = np.concatenate([n for _, n, _, _ in ce_hist])

        e_w = np.concatenate([w * ((1 - args.lr) ** e_age[k])
                              for k, (e, _, w, _) in enumerate(ce_hist)])
        n_w = np.concatenate([w * ((1 - args.lr) ** n_age[k])
                              for k, (_, n, _, w) in enumerate(ce_hist)])
        if 0.0 < args.lr:
            e_keep = np.concatenate([np.full(len(e), (1 - args.lr) ** e_age[k] >= CE_HIST_EPS)
                                     for k, (e, _, _, _) in enumerate(ce_hist)])
            n_keep = np.concatenate([np.full(len(n), (1 - args.lr) ** n_age[k] >= CE_HIST_EPS)
                                     for k, (_, n, _, _) in enumerate(ce_hist)])
            e_idx, e_w, n_idx, n_w = e_idx[e_keep], e_w[e_keep], n_idx[n_keep], n_w[n_keep]
        n_empty = sum(1 for e, _, _, _ in ce_hist if len(e) == 0)
        print(f"[ce_history] refit on {T} round(s){f' ({n_empty} with no elites)' if n_empty else ''}: "
              f"{len(e_idx)} elite rows ({len(set(e_idx.tolist()))} unique), "
              f"{len(n_idx):,} negative rows; oldest decay "
              + (f"pos {(1-args.lr)**max(e_age[k] for k, (e, _, _, _) in enumerate(ce_hist) if len(e)):.4f} / "
                 f"neg {(1-args.lr)**(T-1):.4f} (classwise)")
              + f"; elite w range {e_w.min():.3g}-{e_w.max():.3g}")
        q = run_CE_logreg(store.rows(e_idx), store.rows(n_idx), store,
                          C=args.logreg_C, sample_weight=e_w, neg_weight=n_w)
        return q / q.sum()

    budget_w = locals().get("budget_w", 0.0)
    budget_n = locals().get("budget_n", 0.0)
    budget_k = locals().get("budget_k", 0.0)
    budget_F = float(getattr(args, "ce_budget_frac", 0.0) or 0.0)
    budget_r2 = float(getattr(args, "ce_budget_rse", 0.10)) ** 2
    budget_cap = float(getattr(args, "ce_max_infer", 0) or 0) or float("inf")

    def _budget_state(next_N):
        """(exhausted, p_hat, N_uniform, B) from everything drawn so far."""
        if budget_F <= 0 or budget_n <= 0 or budget_w <= 0:
            return (budget_n + next_N > budget_cap), float("nan"), float("nan"), budget_cap
        p_hat = budget_w / budget_n
        n_uni = (1.0 - p_hat) / (p_hat * budget_r2)
        B = min(n_uni / budget_F, budget_cap)
        return (budget_n + next_N > B), p_hat, n_uni, B

    r, N = 0, ladder[0]
    for r in range(1, total_rounds + 1):
        if budget_final:
            budget_stopped = True
            r -= 1
            break
        N = ladder[(r - 1) // args.rounds]
        if (r - 1) % args.rounds == 0 and r > 1:
            print(f"[ce_ladder] N={ladder[(r - 2) // args.rounds]:,} -> {N:,} at round {r}; "
                  f"CE infer so far: {CE_infer_num:,}")
        if budget_w > 0:
            _sm = float(getattr(args, "ce_additive_smooth", 0.0) or 0.0)
            _p = (budget_w + _sm) / (budget_n + 2.0 * _sm)
            if _sm > 0:
                print(f"[ce_adaptive] round {r}: sizing with smoothed p_hat {_p:.3e} "
                      f"(alpha {_sm:g}; plain {budget_w / budget_n:.3e}, {budget_k:.0f} positives, "
                      f"sum of weights {budget_w:.3f})")
            _E = float(args.ce_min_round_ess or 0)
            _n_rate = 1.0 / _p
            _hit = budget_k / budget_n
            _n_hit = (_E / _hit) if (_E > 0 and _hit > 0) else float("inf")
            _prev, N = N, max(1, int(round(min(_n_rate, _n_hit))))
            print(f"[ce_adaptive] round {r}: p_hat {_p:.3e}, hit rate {_hit:.3e} "
                  f"(measured enrichment x{_hit / _p:.1f}) -> N = min(1/p_hat = "
                  f"{_n_rate:,.0f}, {_E:g}/hit_rate = {_n_hit:,.0f}) = {N:,} (schedule "
                  f"said {_prev:,}); clearing ESS {_E:g} here proves Q is >= "
                  f"{_E * _n_rate / N:.0f}x uniform")
        _bx, _bp, _bn, _bB = _budget_state(N)
        if budget_F > 0 and budget_w <= 0:
            print(f"[ce_budget] before round {r}: no positive yet, so there is no p to size a "
                  f"budget against -- only --ce_max_infer {budget_cap:,.0f} applies "
                  f"({budget_n:,.0f} draws so far; --rounds {total_rounds}).")
        elif budget_F > 0:
            print(f"[ce_budget] before round {r}: p_hat {_bp:.3e}; uniform needs "
                  f"{_bn:,.0f} for RSE {100*(budget_r2**0.5):g}%; budget {_bB:,.0f}; "
                  f"spent {budget_n:,.0f} ({100*budget_n/_bB:.0f}%)")
        if _bx:
            _left = int(_bB - budget_n)
            if _left >= 1:
                print(f"[ce_budget] round {r} would need {N:,} draws, taking the run to "
                      f"{budget_n + N:,.0f} > budget {_bB:,.0f}. Drawing the {_left:,} that "
                      f"remain as the FINAL round, then one last refit.")
                N = _left
                budget_final = True
            else:
                print(f"[ce_stop] CE budget: round {r} would need {N:,} draws, taking the run "
                      f"to {budget_n + N:,.0f} > {_bB:,.0f} = (uniform {_bn:,.0f} for RSE "
                      f"{100*(budget_r2**0.5):g}%) / {budget_F:g}. Spent {budget_n:,.0f}, "
                      f"nothing left to draw. --ce_min_round_ess {args.ce_min_round_ess} was "
                      f"never met (last round ESS {last_ess:.1f}); keeping the standing refit.")
                budget_stopped = True
                r -= 1
                break

        Q_t = probs_q if ce_alpha <= 0 else (1.0 - ce_alpha) * probs_q + ce_alpha * P_unif
        sampled_indices = rng.choice(n_data, size=N, replace=True, p=Q_t)
        failures = _generate_and_judge(dataset, sampled_indices, args, gen_gpus, guard_gpus,
                                          positive_logger, cache_fail)
        CE_infer_num += N
        budget_n += N

        positive_fc = failures[failures > 0.0]
        if positive_fc.shape[0] == 0:
            ce_hist.append((sampled_indices[:0], sampled_indices,
                            np.empty(0, dtype=float), P_unif / Q_t[sampled_indices]))
            if any(len(e) for e, _, _, _ in ce_hist):
                print(f"[DP] Round {r}: no elite found; keeping its {N:,} negatives "
                      f"and refitting on the history")
                probs_q = _logreg_refit()
            else:
                print(f"[DP] Round {r}: no elite found; keeping its {N:,} negatives "
                      f"(no positive yet, Q stays uniform)")
            _save_ckpt(r)
            continue
        elite_mask = failures >= rho_hat
        elite_indices = sampled_indices[elite_mask]
        elite_weights = P_unif / Q_t[elite_indices]
        budget_w += float(np.asarray(elite_weights, dtype=float).sum())
        budget_k += float(len(elite_weights))

        n_unique = len({int(i) for i in elite_indices})
        print(f"[DP] Round {r} || rho_hat: {rho_hat:.3f}, elites: {len(elite_indices)} "
              f"({n_unique} unique), CE infer: {CE_infer_num}")
        print(f"elites counter: {Counter(elite_indices)}")

        neg_indices = sampled_indices[~elite_mask]

        w_pos = np.asarray(elite_weights, dtype=float)
        n_pos = int(w_pos.size)
        ess_r = float(w_pos.sum() ** 2 / (w_pos ** 2).sum()) if n_pos else 0.0
        if args.ce_min_round_ess > 0 and ess_r >= args.ce_min_round_ess and r == 1:
            print(f"[ce_round] round 1 already clears the bar "
                  f"({n_pos} positives, ESS={ess_r:.1f} >= "
                  f"{args.ce_min_round_ess}) -- but round 1 draws from UNIFORM, so "
                  f"stopping here would save P as the proposal. Fitting once and "
                  f"continuing; raise --ce_min_round_ess above {ess_r:.0f} if you "
                  f"want CE to actually improve on uniform for this category.")
        n_train_pos = len({int(i) for e, _, _, _ in ce_hist for i in e})
        if args.ce_min_round_ess > 0 and ess_r >= args.ce_min_round_ess and r > 1:
            print(f"[ce_stop] round {r}: {n_pos} positives from Q_t "
                  f"(Q_t fit on {n_train_pos} unique positives), "
                  f"ESS={ess_r:.1f} >= --ce_min_round_ess "
                  f"{args.ce_min_round_ess}; keeping THIS Q (the one that "
                  f"earned that yield, not the refit) and stopping. "
                  f"CE infer: {CE_infer_num:,} (INCLUDES this round -- the "
                  f"inference was spent, and it is what validated the Q). Its draws "
                  f"are not kept for FITTING though: a round enters the history only "
                  f"if it both sampled AND updated, so the checkpoint records round "
                  f"{r - 1}.")
            stopped_at = r
            last_ess, last_round, last_phat = ess_r, r, float(w_pos.sum() / N)
            break
        if args.ce_min_round_ess > 0:
            print(f"[ce_round] {n_pos} positives, ESS={ess_r:.1f} "
                  f"(need {args.ce_min_round_ess}; Q_t fit on {n_train_pos} unique positives)")
        last_ess, last_round, last_phat = ess_r, r, float(w_pos.sum() / N)

        ce_hist.append((elite_indices, neg_indices,
                        elite_weights, P_unif / Q_t[neg_indices]))
        probs_q = _logreg_refit()

        _save_ckpt(r)
    q_ess, q_ess_round, q_ess_phat = last_ess, last_round, last_phat

    budget_stopped = budget_stopped or budget_final

    if budget_w <= 0 and stopped_at is None:
        probs_q = np.full(n_data, P_unif)
        print(f"[ce_q] no positive in {CE_infer_num:,} CE draws: saving the uniform P as Q.")

    with open(q_save_path, "wb") as f:
        pickle.dump({
            "probs_q": probs_q, "cache_fail": cache_fail,
            "rho_hat": rho_hat, "CE_infer_num": CE_infer_num,
            "ce_round_ess": q_ess, "ce_round_ess_round": q_ess_round,
            "ce_stopped_at": stopped_at,
            "ce_ladder_N": int(N),
        }, f)
    print(f"Saved CE state -> {q_save_path}")
    if stopped_at is not None:
        print(f"[ce_q] saved proposal is the one that drew round {q_ess_round} "
              f"(ESS {q_ess:.1f}); selected by the ESS stop")
    else:
        _why = ("the CE-budget stop (--ce_budget_frac) ended the run" if budget_stopped
                else "the run used all its rounds")
        print(f"[ce_q] {_why} without clearing --ce_min_round_ess "
              f"{args.ce_min_round_ess:g}. Saved proposal is the refit AFTER the last round "
              f"drawn: it is trained on every positive the run found, and never drew a round "
              f"itself. The last round with positives was round {q_ess_round} (ESS {q_ess:.1f}), "
              f"drawn from the proposal one refit earlier.")

    if stopped_at is not None:
        _save_ckpt(stopped_at - 1, infer_override=CE_infer_num - N)
    else:
        _save_ckpt(r)
    print(f"[ce_ckpt] saved (pass it to another run's --q_init to warm-start):"
          f"\n  {ckpt}")

    return probs_q, cache_fail, rho_hat, CE_infer_num


def build_uniform_probs(n: int) -> Dict[int, float]:
    return {i: 1.0 / n for i in range(n)}


def smoothing(probs_q, probs_uniform: Dict[int, float], alpha: float) -> Dict[int, float]:
    """Mix Q with the uniform P: (1-alpha) Q + alpha P, renormalized."""
    Q_smoothed = {i: (1 - alpha) * probs_q[i] + alpha * probs_uniform[i] for i in range(len(probs_q))}
    total = sum(Q_smoothed.values())
    return {i: v / total for i, v in Q_smoothed.items()}


def run_CE_logreg(elite_embeds, neg_embeds, store: EmbeddingStore, C=1.0, sample_weight=None,
                  neg_weight=None) -> np.ndarray:
    """Cross-Entropy update of Q via a logistic-regression discriminator."""
    X = np.concatenate([elite_embeds, neg_embeds], axis=0)
    y = np.concatenate([np.ones(len(elite_embeds)), np.zeros(len(neg_embeds))])
    sw = None
    if sample_weight is not None or neg_weight is not None:
        ew = (np.ones(len(elite_embeds)) if sample_weight is None
              else np.array(sample_weight, dtype=float))
        nw = (np.ones(len(neg_embeds)) if neg_weight is None
              else np.array(neg_weight, dtype=float))
        for v in (ew, nw):
            tot = v.sum()
            if tot > 0:
                v *= len(v) / tot
        sw = np.concatenate([ew, nw])
    clf = LogisticRegression(max_iter=1000, C=C, class_weight="balanced")
    clf.fit(X, y, sample_weight=sw)
    probs = np.empty(len(store), dtype=np.float64)
    for s, chunk in store.iter_chunks():
        probs[s:s + chunk.shape[0]] = clf.predict_proba(chunk)[:, 1]
    total = probs.sum()
    if total <= 0:
        return np.full(len(store), 1.0 / len(store))
    return probs / total


def _load_q_cache(args):
    path = q_cache_path(args)
    if not os.path.exists(path):
        raise FileNotFoundError(f"q_cache not found: {path}\nRun --stage ce first "
                                f"(with the same judge args).")
    with open(path, "rb") as f:
        st = pickle.load(f)
    print(f"Loaded q_cache: {path} (CE infer: {st['CE_infer_num']})")
    return st
