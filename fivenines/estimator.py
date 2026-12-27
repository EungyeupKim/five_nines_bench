"""From importance weights to a rate and its confidence interval."""

import json
import os

import numpy as np
import scipy.stats

from fivenines.outputs import bounds_output_path


def scores(conf: float) -> float:
    """Two-sided normal z-score for a confidence level."""
    return scipy.stats.norm.ppf(1.0 - (1.0 - conf) / 2)


def normal_approx_bound(conf, sampled_Q):
    """Half-width of the normal-approximation CI for the mean of `sampled_Q`."""
    z_Q = scores(conf)
    n = len(sampled_Q)
    Q_var_hat = 1 / (n - 1) * ((np.array(sampled_Q) - np.mean(sampled_Q)) ** 2).sum()
    return z_Q * np.sqrt(Q_var_hat / n)


def generate_1_2_5_sequence(max_val, start=1000):
    """1/2/5 * 10^k sequence in [start, max_val], with max_val ITSELF as the final rung.
    """
    multipliers = [1, 2, 5]
    result = []
    magnitude = start // 10
    while True:
        for m in multipliers:
            val = m * magnitude
            if val < start:
                continue
            if val > max_val:
                if max_val >= start and (not result or result[-1] != max_val):
                    result.append(max_val)
                return result
            result.append(val)
        magnitude *= 10

def compute_and_save_bounds(args, fc_Q, Q_indices, rho_hat, probs_q_smooth,
                            max_eval_size, Q_from_cache, CE_infer_num, n_data):
    """Eval-size ladder: for each eval_size in generate_1_2_5_sequence(...),
    compute the importance-weighted Q bounds."""
    save_path = "./final_results"
    os.makedirs(save_path, exist_ok=True)
    eval_size_list = generate_1_2_5_sequence(max_val=int(1 / 1e-3 * args.eval_multiplies), start=1000)
    conf = args.confidence_level
    P_unif = 1.0 / n_data

    get_output_path = lambda eval_size: bounds_output_path(args, eval_size)

    all_is_weights, cache_cnt_total, prev = [], 0, 0
    for eval_size in eval_size_list:
        if eval_size > max_eval_size:
            break
        for pos in range(prev, eval_size):
            idx = int(Q_indices[pos])
            all_is_weights.append((P_unif / probs_q_smooth[idx]) if fc_Q[pos] >= rho_hat else 0.0)
            if Q_from_cache[pos]:
                cache_cnt_total += 1

        w = np.asarray(all_is_weights)
        Q_mean = float(w.mean())
        Q_bound = normal_approx_bound(conf, all_is_weights)
        Q_lo, Q_hi = Q_mean - Q_bound, Q_mean + Q_bound
        bounds = (Q_lo, Q_hi)
        infer_nums = (CE_infer_num, eval_size - cache_cnt_total, eval_size)
        sw2 = float((w ** 2).sum())
        stats = {"p_hat": Q_mean, "se": float(Q_bound / scores(conf)),
                 "ess": float(w.sum() ** 2 / sw2) if sw2 > 0 else 0.0,
                 "positives": int((w > 0).sum())}
        with open(get_output_path(eval_size), "w") as f:
            json.dump([bounds, infer_nums, stats], f)
        print(f"[eval_size={eval_size}] p_hat={Q_mean:.3e} se={stats['se']:.2e} "
              f"CI[{Q_lo:.3e},{Q_hi:.3e}] ESS={stats['ess']:.1f} positives={stats['positives']} "
              f"Q_infer={eval_size - cache_cnt_total}/{eval_size}")

        prev = eval_size
