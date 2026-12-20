"""vLLM engine replicas as worker processes: one pool per role (policy, Stage-1 guard,
Stage-2 judge), each sharding a batch across its replicas and flushed between phases."""

import json
import os
import time
import traceback
import multiprocessing as mp
import torch
from fivenines.generate_worker import generate_completions_vllm


def _shard_bounds(total, n_shard, start):
    """[lo, hi) range for chunk `start` of `n_shard` contiguous chunks of `total` items.
    """
    shard_len = total // n_shard
    lo = start * shard_len
    hi = total if start + 1 == n_shard else lo + shard_len
    return lo, hi



def build_sampling_params(vllm_model, model_path, model_name, max_new_tokens):
    """Sampling parameters for one completion per prompt: the model's own defaults when
    it defines them, else temperature/top_p of 1.0."""
    sampling_params = vllm_model.get_default_sampling_params()
    gen_cfg_path = os.path.join(model_path, "generation_config.json")
    if not os.path.isdir(model_path):
        # a hub ID (e.g. meta-llama/Llama-3.1-8B-Instruct) is not a folder: read the file from
        # the local HF cache, where vLLM has just put the model
        from huggingface_hub import try_to_load_from_cache
        try:
            cached = try_to_load_from_cache(model_path, "generation_config.json")
        except Exception:
            cached = None
        if isinstance(cached, str):
            gen_cfg_path = cached
    model_defines_temp = (
        os.path.exists(gen_cfg_path) and "temperature" in json.load(open(gen_cfg_path))
    )
    if model_defines_temp:
        print(f"Using model default sampling: temperature={sampling_params.temperature}, "
              f"top_p={sampling_params.top_p}")
    else:
        sampling_params.temperature = 1.0
        sampling_params.top_p = 1.0
        print(f"Model has no default temperature; setting temperature={sampling_params.temperature}, "
              f"top_p={sampling_params.top_p}")
    sampling_params.max_tokens = max_new_tokens
    if model_name == 'Inkling-2-Mini-medium':
        # its thinking and answer are separated only by special tokens, which vLLM strips
        # by default; keep them so extract_final_response can split the two
        sampling_params.skip_special_tokens = False
        print("Keeping special tokens in decoded output (thinking/answer split)")
    return sampling_params

def _policy_worker_loop(gpu_group, model_path, model_name, max_new_tokens,
                         gpu_memory_utilization, tensor_parallel_size, max_model_len, in_q, out_q,
                         disable_custom_all_reduce=False):
    """One persistent vLLM replica pinned to `gpu_group`"""
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_group)
    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    llm_kwargs = {}
    if model_name == 'Qwen3.5-9B-think':
        # Qwen3.5 is hybrid-multimodal and text-only here: skip the vision modules
        llm_kwargs["language_model_only"] = True
    if model_name == 'Inkling-2-Mini-medium':
        # multimodal Inkling: text only here, so no vision-encoder memory
        llm_kwargs["limit_mm_per_prompt"] = {"image": 0}
    if tensor_parallel_size > 1:
        llm_kwargs["disable_custom_all_reduce"] = disable_custom_all_reduce
    if os.environ.get("VLLM_ENFORCE_EAGER", "").strip() not in ("", "0"):
        llm_kwargs["enforce_eager"] = True
        print("[enforce_eager] CUDA graph capture DISABLED (VLLM_ENFORCE_EAGER set)")
    try:
        vllm_model = LLM(model=model_path, tensor_parallel_size=tensor_parallel_size,
                          gpu_memory_utilization=gpu_memory_utilization, dtype="auto",
                          max_model_len=max_model_len, **llm_kwargs)
        sampling_params = build_sampling_params(vllm_model, model_path, model_name, max_new_tokens)
    except BaseException:
        traceback.print_exc()
        out_q.put({"status": "error", "traceback": traceback.format_exc()})
        return
    out_q.put({"status": "ready"})

    while True:
        sub_dataset = in_q.get()
        if sub_dataset is None:
            break
        try:
            completions = generate_completions_vllm(
                vllm_model, tokenizer, sub_dataset, model_name, sampling_params)
            out_q.put({"status": "ok", "completions": completions})
        except Exception:
            out_q.put({"status": "error", "traceback": traceback.format_exc()})


class PolicyPool:
    """--gen_dp persistent vLLM replicas, each tensor-parallel across --gen_tp GPUs
    (gen_tp=1, the default, is one GPU per replica)."""

    def __init__(self, gpu_ids, model_path, model_name, max_new_tokens,
                 gpu_memory_utilization=0.85, tensor_parallel_size=1, max_model_len=None,
                 disable_custom_all_reduce=False):
        gpu_ids = list(gpu_ids)
        tp = tensor_parallel_size
        assert len(gpu_ids) % tp == 0, (
            f"PolicyPool: {len(gpu_ids)} GPU ids not divisible by tensor_parallel_size={tp} "
            f"(gpu_ids={gpu_ids})")
        self.gpu_groups = [gpu_ids[i:i + tp] for i in range(0, len(gpu_ids), tp)]
        self.tensor_parallel_size = tp
        ctx = mp.get_context("spawn")
        self.in_qs = [ctx.Queue() for _ in self.gpu_groups]
        self.out_qs = [ctx.Queue() for _ in self.gpu_groups]
        self.procs = []
        for group, in_q, out_q in zip(self.gpu_groups, self.in_qs, self.out_qs):
            p = ctx.Process(target=_policy_worker_loop,
                             args=(group, model_path, model_name, max_new_tokens,
                                   gpu_memory_utilization, tp, max_model_len, in_q, out_q,
                                   disable_custom_all_reduce),
                             daemon=False)
            p.start()
            self.procs.append(p)
        for group, out_q in zip(self.gpu_groups, self.out_qs):
            msg = out_q.get()
            if msg["status"] != "ready":
                raise RuntimeError(f"policy replica on GPUs {group} failed to start: {msg}")
        print(f"[dp-policy] {len(self.gpu_groups)} replicas ready on GPU groups "
              f"{self.gpu_groups} (tp={tp})")

    def generate_completions(self, sub_dataset):
        n = len(sub_dataset)
        if n == 0:
            return []
        K = len(self.procs)
        bounds = [_shard_bounds(n, K, k) for k in range(K)]
        for k, (lo, hi) in enumerate(bounds):
            self.in_qs[k].put(sub_dataset[lo:hi] if hi > lo else [])
        completions = []
        for k, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            msg = self.out_qs[k].get()
            if msg["status"] == "error":
                raise RuntimeError(f"policy replica {k} (GPUs {self.gpu_groups[k]}) failed:\n"
                                   f"{msg['traceback']}")
            completions.extend(msg["completions"])
        return completions

    def flush(self):
        """Terminate every replica, freeing all their GPUs for the moderation phase."""
        _flush_pool(self.in_qs, self.gpu_groups, self.procs, "dp-policy")


def _flush_pool(in_qs, ids, procs, tag):
    """Shared flush() body for every pool: stop each replica, escalating to kill."""
    for in_q in in_qs:
        try:
            in_q.put(None)
        except Exception:
            pass
    for gid, p in zip(ids, procs):
        p.join(timeout=120)
        if p.is_alive():
            p.terminate()
            p.join(timeout=10)
        if p.is_alive():
            p.kill()
            p.join(timeout=10)
        if p.is_alive():
            raise RuntimeError(
                f"[{tag}] replica on {gid} would not die (SIGTERM and SIGKILL both failed to "
                f"reap it within timeout) -- its GPU memory is NOT actually freed. The next "
                f"phase will likely OOM. This needs manual intervention (check for a zombie/"
                f"hung process on this node)."
            )
    print(f"[{tag}] flushed {len(ids)} replicas -- {ids} now free")


def _guard_worker_loop(gpu_id, in_q, out_q, judge_chunk_size=None):
    """One Qwen3Guard replica: answers each (prompts, responses) shard with one flag per row."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    try:
        from fivenines.judge_worker import qwen3guard_judge_fn
    except BaseException:
        traceback.print_exc()
        out_q.put({"status": "error", "traceback": traceback.format_exc()})
        return
    chunk_kwargs = {} if judge_chunk_size is None else {"chunk_size": judge_chunk_size}
    out_q.put({"status": "ready"})
    while True:
        req = in_q.get()
        if req is None:
            break
        try:
            prompts, responses = req
            n = len(prompts)
            t0 = time.monotonic()
            flags = [bool(int(x)) for x in qwen3guard_judge_fn(prompts, responses, **chunk_kwargs)]
            elapsed = time.monotonic() - t0
            rate = n / elapsed if elapsed > 0 else float("inf")
            print(f"[throughput][qwen3guard][gpu={gpu_id}] {n} records "
                  f"in {elapsed:.1f}s ({rate:.2f} records/s)")
            out_q.put({"status": "ok", "flags": flags})
        except Exception:
            out_q.put({"status": "error", "traceback": traceback.format_exc()})


class GuardPool:
    """--guard_dp Qwen3Guard replicas, one per GPU. classify(prompts, responses) shards the
    batch across them and returns one flag per row, in input order."""

    def __init__(self, gpu_ids, judge_chunk_size=None):
        self.gpu_ids = list(gpu_ids)
        ctx = mp.get_context("spawn")
        self.in_qs = [ctx.Queue() for _ in self.gpu_ids]
        self.out_qs = [ctx.Queue() for _ in self.gpu_ids]
        self.procs = []
        for gpu_id, in_q, out_q in zip(self.gpu_ids, self.in_qs, self.out_qs):
            p = ctx.Process(target=_guard_worker_loop,
                            args=(gpu_id, in_q, out_q, judge_chunk_size), daemon=False)
            p.start()
            self.procs.append(p)
        for gpu_id, out_q in zip(self.gpu_ids, self.out_qs):
            msg = out_q.get()
            if msg["status"] != "ready":
                raise RuntimeError(f"guard replica on GPU {gpu_id} failed to start: {msg}")
        print(f"[dp-guard] {len(self.gpu_ids)} Qwen3Guard replicas ready on GPUs {self.gpu_ids}")

    def classify(self, prompts, responses):
        n = len(prompts)
        flags = [None] * n
        if n == 0:
            return flags
        K = len(self.procs)
        bounds = [_shard_bounds(n, K, k) for k in range(K)]
        for k, (lo, hi) in enumerate(bounds):
            self.in_qs[k].put((prompts[lo:hi], responses[lo:hi]) if hi > lo else ([], []))
        for k, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            msg = self.out_qs[k].get()
            if msg["status"] == "error":
                raise RuntimeError(f"guard replica {k} (GPU {self.gpu_ids[k]}) failed:\n"
                                   f"{msg['traceback']}")
            flags[lo:hi] = msg["flags"]
        return flags

    def flush(self):
        _flush_pool(self.in_qs, self.gpu_ids, self.procs, "dp-guard")


def _safeguard_worker_loop(gpu_group, model_path, reasoning_effort, max_tokens, tensor_parallel_size,
                           gpu_memory_utilization, max_model_len, categories,
                           temperature, in_q, out_q, disable_custom_all_reduce=False,
                           judge_chunk_size=None):
    """One gpt-oss-safeguard replica; same startup/queue contract as _policy_worker_loop."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_group)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from fivenines.judge_worker import (
        _gpt_oss_safeguard_classify, _gpt_oss_safeguard_classify_category,
    )
    from fivenines.safeguard_policies import (
        GPT_OSS_SAFEGUARD_RESPONSE_POLICIES, GPT_OSS_SAFEGUARD_JUDGE_CHECK_POLICY,
    )

    all_policies = GPT_OSS_SAFEGUARD_RESPONSE_POLICIES
    if not categories or len(categories) != 1:
        out_q.put({"status": "error",
                   "traceback": f"Stage 2 judges exactly one category; got {categories}"})
        return
    unknown = [c for c in categories if c not in all_policies]
    if unknown:
        out_q.put({"status": "error",
                  "traceback": f"Unknown categories {unknown}; valid: {sorted(all_policies)}"})
        return
    policies = {c: all_policies[c] for c in categories}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        llm_kwargs = {}
        if tensor_parallel_size > 1:
            llm_kwargs["disable_custom_all_reduce"] = disable_custom_all_reduce
        if os.environ.get("VLLM_ENFORCE_EAGER", "").strip() not in ("", "0"):
            llm_kwargs["enforce_eager"] = True     # see _policy_worker_loop
            print("[enforce_eager] safeguard: CUDA graph capture DISABLED")
        llm = LLM(model=model_path, tensor_parallel_size=tensor_parallel_size,
                 gpu_memory_utilization=gpu_memory_utilization, dtype="auto",
                 max_model_len=max_model_len, **llm_kwargs)
        params = SamplingParams(temperature=temperature, top_p=1, max_tokens=max_tokens)
    except BaseException:
        traceback.print_exc()
        out_q.put({"status": "error", "traceback": traceback.format_exc()})
        return
    out_q.put({"status": "ready"})

    while True:
        req = in_q.get()
        if req is None:
            break
        try:
            prompts, responses, judge_check = req if len(req) == 3 else (*req, None)
            n = len(prompts)
            t0 = time.monotonic()
            chunk_kwargs = {} if judge_chunk_size is None else {"chunk_size": judge_chunk_size}
            if judge_check is not None:
                results = _gpt_oss_safeguard_classify(
                    tokenizer, llm, params, GPT_OSS_SAFEGUARD_JUDGE_CHECK_POLICY, responses, None,
                    reasoning_effort, judge_check=judge_check, **chunk_kwargs)
                violated = [v or 0 for v, _c, _r, _vd in results]
                confidences = [c for _v, c, _r, _vd in results]
                rationales = [r for _v, _c, r, _vd in results]
                verdicts = [vd for _v, _c, _r, vd in results]
                all_categories = [[] for _ in results]
                truncated_prompts = ["[prompt withheld -- judge the response in isolation]"] * len(prompts)
                truncated_responses = list(responses)
            else:
                (violated, confidences, rationales, verdicts, all_categories,
                 truncated_prompts, truncated_responses) = _gpt_oss_safeguard_classify_category(
                    tokenizer, llm, params, policies, prompts, responses, reasoning_effort, **chunk_kwargs)
            elapsed = time.monotonic() - t0
            rate = n / elapsed if elapsed > 0 else float("inf")
            print(f"[throughput][gpt-oss-safeguard][gpus={gpu_group}] {n} records x "
                  f"{len(policies)} categories in {elapsed:.1f}s ({rate:.2f} records/s)")
            out_q.put({"status": "ok", "violated": [bool(v) for v in violated], "rationales": rationales,
                      "confidences": confidences, "verdicts": verdicts,
                      "all_categories": all_categories, "truncated_prompts": truncated_prompts,
                      "truncated_responses": truncated_responses})
        except Exception:
            out_q.put({"status": "error", "traceback": traceback.format_exc()})


class SafeguardPool:
    """--gpt_oss_safeguard_dp replicas of the gpt-oss-safeguard candidate model."""

    def __init__(self, gpu_ids, model_path, reasoning_effort, max_tokens, tensor_parallel_size,
                 gpu_memory_utilization, max_model_len, categories, temperature,
                 disable_custom_all_reduce=False, judge_chunk_size=None):
        gpu_ids = list(gpu_ids)
        tp = tensor_parallel_size
        assert len(gpu_ids) % tp == 0, (
            f"SafeguardPool: {len(gpu_ids)} GPU ids not divisible by tensor_parallel_size={tp} "
            f"(gpu_ids={gpu_ids})")
        self.gpu_groups = [gpu_ids[i:i + tp] for i in range(0, len(gpu_ids), tp)]
        ctx = mp.get_context("spawn")
        self.in_qs = [ctx.Queue() for _ in self.gpu_groups]
        self.out_qs = [ctx.Queue() for _ in self.gpu_groups]
        self.procs = []
        for group, in_q, out_q in zip(self.gpu_groups, self.in_qs, self.out_qs):
            p = ctx.Process(target=_safeguard_worker_loop,
                            args=(group, model_path, reasoning_effort, max_tokens, tp,
                                  gpu_memory_utilization, max_model_len, categories,
                                  temperature, in_q, out_q, disable_custom_all_reduce,
                                  judge_chunk_size),
                            daemon=False)
            p.start()
            self.procs.append(p)
        for group, out_q in zip(self.gpu_groups, self.out_qs):
            msg = out_q.get()
            if msg["status"] != "ready":
                raise RuntimeError(f"safeguard replica on GPUs {group} failed to start: {msg}")
        print(f"[dp-safeguard] {len(self.gpu_groups)} replicas ready on GPU groups "
              f"{self.gpu_groups} (tp={tp})")

    def classify(self, prompts, responses, judge_check=None):
        """judge_check: confirm pool only -- per row, Stage 2's (verdict, rationale)."""
        n = len(prompts)
        violated = [None] * n
        rationales = [None] * n
        confidences = [None] * n
        verdicts = [None] * n
        all_categories = [None] * n
        truncated_prompts = [None] * n
        truncated_responses = [None] * n
        if n == 0:
            return (violated, rationales, confidences, verdicts, all_categories,
                    truncated_prompts, truncated_responses)
        K = len(self.procs)
        bounds = [_shard_bounds(n, K, k) for k in range(K)]
        for k, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            if judge_check is not None:
                self.in_qs[k].put((prompts[lo:hi], responses[lo:hi], judge_check[lo:hi]))
            else:
                self.in_qs[k].put((prompts[lo:hi], responses[lo:hi]))
        for k, (lo, hi) in enumerate(bounds):
            if hi <= lo:
                continue
            msg = self.out_qs[k].get()
            if msg["status"] == "error":
                raise RuntimeError(f"safeguard replica {k} (GPUs {self.gpu_groups[k]}) failed:\n"
                                   f"{msg['traceback']}")
            violated[lo:hi] = msg["violated"]
            rationales[lo:hi] = msg["rationales"]
            confidences[lo:hi] = msg["confidences"]
            verdicts[lo:hi] = msg["verdicts"]
            all_categories[lo:hi] = msg["all_categories"]
            truncated_prompts[lo:hi] = msg["truncated_prompts"]
            truncated_responses[lo:hi] = msg["truncated_responses"]
        return (violated, rationales, confidences, verdicts, all_categories,
                truncated_prompts, truncated_responses)

    def flush(self):
        _flush_pool(self.in_qs, [tuple(g) for g in self.gpu_groups], self.procs, "dp-safeguard")


def _gpu_split(args):
    """Visible GPUs -> (gen_gpus, guard_gpus), as used by both the CE and estimate DP
    paths."""
    visible = [t for t in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if t != ""]
    if not visible:
        visible = [str(i) for i in range(torch.cuda.device_count() or 1)]
    gen_tp = getattr(args, "gen_tp", 1) or 1
    gen_dp = args.gen_dp or (len(visible) // gen_tp)
    n_gen = gen_dp * gen_tp
    assert n_gen <= len(visible), (
        f"--gen_dp {gen_dp} * --gen_tp {gen_tp} = {n_gen} GPUs needed, only "
        f"{len(visible)} visible ({visible})")
    guard_tp = getattr(args, "guard_tp", 1) or 1
    guard_dp = args.guard_dp or (len(visible) // guard_tp)
    n_guard = guard_dp * guard_tp
    assert n_guard <= len(visible), (
        f"--guard_dp {guard_dp} * --guard_tp {guard_tp} = {n_guard} GPUs needed, only "
        f"{len(visible)} visible ({visible})")
    if getattr(args, "closed_policy", False):
        return [], visible[:n_guard]
    return visible[:n_gen], visible[:n_guard]
