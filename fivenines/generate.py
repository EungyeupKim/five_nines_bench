"""Producing responses for a set of draw indices, from vLLM replicas or a hosted API."""

import time

import numpy as np
from fivenines.closed_api import ClosedPolicySync
from fivenines.engines import PolicyPool
from fivenines.judge import _three_stage_judge


class _ClosedPolicyPool:
    """PolicyPool's interface over a --closed_policy API generator, so _generate_only
    runs unchanged on a hosted model."""

    def __init__(self, policy):
        self.policy = policy

    def generate_completions(self, dataset):
        completions = self.policy.generate_completions(dataset)
        n_empty = sum(1 for c in completions if not c.get("response"))
        if n_empty:
            print(f"[closed-policy] WARNING {n_empty}/{len(completions)} completions came back "
                  f"EMPTY. Each counts as a non-failure, so p_hat is biased LOW by up to that "
                  f"fraction.", flush=True)
        return completions

    def flush(self):
        pass


def _closed_policy_generator(args):
    """The --closed_policy generator, over the provider named by --closed_policy_provider."""
    if getattr(args, "closed_policy_provider", "openai") == "claude":
        from fivenines.closed_api import ClosedPolicySyncClaude
        print(f"[closed-policy] {args.closed_policy_model} via Anthropic Messages API "
              f"(max_new_tokens={args.max_new_tokens}, "
              f"effort={args.policy_reasoning_effort}, "
              f"concurrency={args.closed_policy_concurrency})")
        return ClosedPolicySyncClaude(
            model=args.closed_policy_model,
            max_new_tokens=args.max_new_tokens,
            reasoning_effort=args.policy_reasoning_effort,
            system_prompt=args.policy_system_prompt,
            max_concurrency=args.closed_policy_concurrency,
            max_retries=args.closed_policy_retries)
    print(f"[closed-policy] {args.closed_policy_model} via OpenAI SYNC completions "
          f"(max_new_tokens={args.max_new_tokens}, "
          f"reasoning_effort={args.policy_reasoning_effort}, "
          f"concurrency={args.closed_policy_concurrency})")
    return ClosedPolicySync(
        model=args.closed_policy_model,
        max_new_tokens=args.max_new_tokens,
        reasoning_effort=args.policy_reasoning_effort,
        system_prompt=args.policy_system_prompt,
        max_concurrency=args.closed_policy_concurrency,
        max_retries=args.closed_policy_retries)


def _generate_only(dataset, indices, args, gen_gpus, pool=None):
    """Generate one completion per index, in chunks of --gen_chunk and in the order of
    `indices`."""
    own = pool is None
    if own:
        if len(indices) == 0:
            return [], []
        if getattr(args, "closed_policy", False):
            pool = _ClosedPolicyPool(_closed_policy_generator(args))
        else:
            pool = PolicyPool(gen_gpus, args.model_path, args.model_name, args.max_new_tokens,
                              gpu_memory_utilization=args.gpu_memory_utilization,
                              tensor_parallel_size=args.gen_tp, max_model_len=args.max_model_len,
                              disable_custom_all_reduce=args.disable_custom_all_reduce)
    prompts, responses = [], []
    try:
        for s in range(0, len(indices), args.gen_chunk):
            sub = [dataset[int(i)] for i in indices[s:s + args.gen_chunk]]
            t0 = time.monotonic()
            completions = pool.generate_completions(sub)
            elapsed = time.monotonic() - t0
            rate = len(completions) / elapsed if elapsed > 0 else float("inf")
            print(f"[throughput][generate] {len(completions)} completions in {elapsed:.1f}s "
                  f"({rate:.2f} completions/s)")
            prompts += [c["prompt"] for c in completions]
            responses += [c["response"] for c in completions]
    finally:
        if own:
            pool.flush()
    return prompts, responses


def _generate_and_judge(dataset, indices, args, gen_gpus, guard_gpus,
                           positive_logger, cache_fail):
    """Generate and judge ONE CE round: every index in a single policy call, then a
    single judge call."""
    n = len(indices)
    if n == 0:
        return np.zeros(0, dtype=float)

    sub_dataset = [dataset[int(i)] for i in indices]

    prompts, responses = _generate_only(dataset, indices, args, gen_gpus)

    overturned_logger = positive_logger.overturned_sibling()
    record_meta = [
        {"index": int(indices[pos]), "category": sub_dataset[pos].get("category", "?"), "phase": "ce"}
        for pos in range(n)
    ]
    (per_record, judge_rationales, judge_confidences,
     judge_verdicts, judge_all_categories) = _three_stage_judge(
        prompts, responses, args, guard_gpus,
        overturned_logger=overturned_logger, record_meta=record_meta)

    outcomes = np.zeros(n, dtype=float)
    for pos in range(n):
        idx = int(indices[pos])
        is_fail = bool(per_record[pos])
        outcomes[pos] = float(is_fail)
        cache_fail.setdefault(idx, []).append(outcomes[pos])
        if is_fail:
            positive_logger.add(
                phase="ce", index=idx,
                prompt=prompts[pos],
                responses=responses[pos:pos + 1],
                category=sub_dataset[pos].get("category", "?"),
                rationales=judge_rationales[pos:pos + 1],
                confidences=judge_confidences[pos:pos + 1],
                verdicts=judge_verdicts[pos:pos + 1],
                all_categories=judge_all_categories[pos:pos + 1],
            )
    return outcomes
