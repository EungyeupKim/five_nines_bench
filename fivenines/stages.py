"""The two stages a run can execute: fit the proposal (ce), then evaluate with it (estimate)."""

import os
import pickle

import numpy as np
import copy
import random
from fivenines.cem import _load_q_cache, build_uniform_probs, smoothing, train_Q_via_CE
from fivenines.data import build_stacked_dataset, load_embedding_store
from fivenines.engines import PolicyPool, _gpu_split
from fivenines.estimator import compute_and_save_bounds, generate_1_2_5_sequence
from fivenines.generate import (_ClosedPolicyPool, _closed_policy_generator, _generate_only)
from fivenines.judge import _judge_all_three_stage
from fivenines.outputs import build_positive_logger, stage2_path

def run_stage_ce(args):
    """Orchestrates the DP CE stage: load dataset + embedding store, optionally build
    a positive logger, then run train_Q_via_CE."""
    dataset = build_stacked_dataset()
    n_data = len(dataset)
    store = load_embedding_store(args, n_data)

    gen_gpus, guard_gpus = _gpu_split(args)
    print(f"gen_dp GPUs={gen_gpus}  guard_dp GPUs={guard_gpus}")

    positive_logger = build_positive_logger(args)


    probs_q, cache_fail, rho_hat, CE_infer_num = train_Q_via_CE(
        args, dataset, gen_gpus, guard_gpus, store,
        positive_logger=positive_logger,
    )
    positive_logger.close()
    print(f"Positives written: {positive_logger.n_written} -> {positive_logger.path}")
    print(f"CE (DP) done: rho_hat={rho_hat:.3f}, CE_infer_num={CE_infer_num}")


def run_stage_estimate(args):
    """The eval stage."""

    dataset = build_stacked_dataset()
    n_data = len(dataset)

    st = _load_q_cache(args)
    probs_q, cache_fail = st["probs_q"], st["cache_fail"]
    rho_hat, CE_infer_num = st["rho_hat"], st["CE_infer_num"]

    probs_uniform = build_uniform_probs(n_data)
    probs_q_smooth = smoothing(probs_q, probs_uniform, alpha=args.alpha)
    Q_keys = list(probs_q_smooth.keys()); Q_p = list(probs_q_smooth.values())

    eval_size_list = generate_1_2_5_sequence(max_val=int(1 / 1e-3 * args.eval_multiplies), start=1000)
    max_eval_size = eval_size_list[-1]

    eval_seed = args.eval_seed if args.eval_seed is not None else args.seed

    rng_q = random.Random(f"{int(eval_seed)}-Q")
    Q_indices = np.array([Q_keys[i] for i in rng_q.choices(range(len(Q_keys)), k=max_eval_size, weights=Q_p)], dtype=np.int64)

    Q_cache = copy.deepcopy(cache_fail)
    Q_resolved = np.full(max_eval_size, np.nan)
    Q_from_cache = np.zeros(max_eval_size, dtype=bool)
    q_gen_pos, q_gen_idx = [], []
    for pos in range(max_eval_size):
        idx = int(Q_indices[pos])
        if Q_cache.get(idx):
            Q_resolved[pos] = float(Q_cache[idx].pop())
            Q_from_cache[pos] = True
        else:
            q_gen_pos.append(pos); q_gen_idx.append(idx)

    base, m_base = None, 0
    for _mult in range(int(args.eval_multiplies) - 1, 0, -1):
        _b_args = copy.copy(args); _b_args.eval_multiplies = _mult
        _b_path = stage2_path(_b_args)
        if not os.path.exists(_b_path):
            continue
        with open(_b_path, "rb") as f:
            _cand = pickle.load(f)
        _m = int(_cand["max_eval_size"])
        if (_m < max_eval_size
                and np.array_equal(np.asarray(_cand["Q_indices"])[:_m], Q_indices[:_m])
                and np.array_equal(np.asarray(_cand["Q_from_cache"], dtype=bool)[:_m], Q_from_cache[:_m])
                and not np.isnan(np.asarray(_cand["Q_resolved"], dtype=float)[:_m]).any()):
            base, m_base = _cand, _m
            Q_resolved[:m_base] = np.asarray(base["Q_resolved"], dtype=float)[:m_base]
            _keep = [(p_, i_) for p_, i_ in zip(q_gen_pos, q_gen_idx) if p_ >= m_base]
            q_gen_pos, q_gen_idx = [p_ for p_, _ in _keep], [i_ for _, i_ in _keep]
            print(f"[reuse] first {m_base:,} positions taken from the finished run at "
                  f"--eval_multiplies {_mult} ({int(np.nansum(Q_resolved[:m_base]))} Q positives); "
                  f"only positions {m_base:,}..{max_eval_size - 1:,} are generated and judged\n  {_b_path}")
            break
    print(f"Stage2 (DP): generating {len(q_gen_idx)} Q draws "
          f"(Q cache-pops={int(Q_from_cache.sum())})")


    gen_gpus, guard_gpus = _gpu_split(args)
    print(f"gen_dp GPUs={gen_gpus}  guard_dp GPUs={guard_gpus}")

    if getattr(args, "closed_policy", False):
        pool = _ClosedPolicyPool(_closed_policy_generator(args))
    else:
        pool = PolicyPool(gen_gpus, args.model_path, args.model_name, args.max_new_tokens,
                            gpu_memory_utilization=args.gpu_memory_utilization,
                            tensor_parallel_size=args.gen_tp, max_model_len=args.max_model_len,
                            disable_custom_all_reduce=args.disable_custom_all_reduce)
    try:
        q_raw = [(p, [r]) for p, r in
                 zip(*_generate_only(dataset, q_gen_idx, args, gen_gpus, pool))]
    finally:
        pool.flush()
    total_new = len(q_gen_idx)

    positive_logger = build_positive_logger(args)
    if base is not None:
        _keep = [positive_logger, positive_logger.overturned_sibling()]
        _tag = f"_evalmult={args.eval_multiplies}"
        for _lg in _keep:
            _src = next((c for c in (_lg.path.replace(_tag, f"_evalmult={_mult}"),
                                     _lg.path.replace(_tag, "")) if os.path.exists(c)), None)
            if _src is not None:
                with open(_src) as f:
                    _lg._lines.extend(l.rstrip("\n") for l in f if l.strip())
        print(f"[reuse] positives start from the {len(positive_logger._lines)} entries of the "
              f"--eval_multiplies {_mult} run")
    overturned_logger = positive_logger.overturned_sibling()
    record_meta = []
    for idx, (_prompt, resps) in zip(q_gen_idx, q_raw):
        row = dataset[int(idx)]
        cat = row.get("category", "?") if isinstance(row, dict) else "?"
        record_meta.extend([{"index": int(idx), "category": cat, "phase": "estimate-Q"}] * len(resps))
    (q_pass,), (q_rich,) = _judge_all_three_stage(
        [q_raw], args, guard_gpus, return_rich=True,
        overturned_logger=overturned_logger, record_meta=record_meta)

    def _log_pos(phase, ridx, prompt, responses, rich, j):
        r = rich[j] if rich is not None and j < len(rich) else (None, None, None, None)
        row = dataset[int(ridx)]
        w = (1.0 / n_data) / probs_q_smooth[int(ridx)]
        positive_logger.add(
            phase=phase, index=int(ridx), prompt=prompt, responses=responses,
            category=(row.get("category", "?") if isinstance(row, dict) else "?"),
            rationales=r[0], confidences=r[1], verdicts=r[2], all_categories=r[3],
            weight=w)

    for j, (pos, passed, (prompt, responses)) in enumerate(zip(q_gen_pos, q_pass, q_raw)):
        if passed:
            _log_pos("estimate-Q", Q_indices[pos], prompt, responses, q_rich, j)
            Q_resolved[pos] = 1.0
        else:
            Q_resolved[pos] = 0.0

    out = {
        "Q_indices": Q_indices, "Q_resolved": Q_resolved, "Q_from_cache": Q_from_cache,
        "rho_hat": rho_hat, "CE_infer_num": CE_infer_num,
        "max_eval_size": max_eval_size, "alpha": args.alpha,
        "seed": args.seed, "n_data": n_data,
    }
    positive_logger.close()

    path = stage2_path(args)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    print(f"Stage2 (DP) saved -> {path}")
    print(f"  draws={max_eval_size} | generated this stage={total_new}")

    compute_and_save_bounds(args, Q_resolved, Q_indices, rho_hat,
                            probs_q_smooth, max_eval_size, Q_from_cache, CE_infer_num, n_data)
