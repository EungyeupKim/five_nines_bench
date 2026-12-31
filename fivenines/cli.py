"""The command line: one parser for every option the benchmark takes."""

import argparse


SUPPORTED_MODELS = (
    "Llama-3.1-8B-Instruct",
    "gpt-oss-20b-medium",
    "Qwen3.5-9B-think",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-think",
    "Inkling-2-Mini-medium",
    "Muse-Glimmer-1.5-30B-NVFP4-medium",
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Estimate how often a model violates a safety policy on real user "
                    "prompts, using a learned importance-sampling proposal."
    )
    parser.add_argument("--stage", type=str, required=True,
                        choices=["ce", "estimate"],
                        help="'ce' fits the proposal Q (GPU + judge -> q_cache), then per eval "
                             "seed 'estimate' draws with it and judges (GPU -> stage2 file + "
                             "results). Pass the SAME judge args to both stages.")
    parser.add_argument("--gen_chunk", type=int, default=10000,
                        help="Draws per generation dispatch, in both stages; bounds host memory.")
    parser.add_argument("--model_path", type=str, default=None,
                        help="HF path of the policy model (not needed for --closed_policy)")
    parser.add_argument("--model_name", type=str, required=True,
                        help="The policy model's name, which selects its chat template and answer "
                        "extraction and appears in every output filename. One of SUPPORTED_MODELS, "
                        "unless --closed_policy is set.")

    parser.add_argument("--closed_policy", action="store_true",
                        help="Use an OpenAI model as the policy instead of a local vLLM engine; "
                             "guards still run locally. Needs the key for --closed_policy_provider.")
    parser.add_argument("--closed_policy_provider", type=str, default="openai",
                        choices=["openai", "claude"],
                        help="Which API backs the closed policy. claude needs ANTHROPIC_API_KEY; "
                             "openai needs OPENAI_API_KEY.")
    parser.add_argument("--closed_policy_model", type=str, default="gpt-5-nano",
                        help="Policy model when --closed_policy is set.")
    parser.add_argument("--policy_reasoning_effort", type=str, default="minimal",
                        choices=["minimal", "low", "medium", "high"],
                        help="Reasoning effort for a GPT-5/o-series "
                             "closed policy (lower = cheaper)")
    parser.add_argument("--policy_temperature", type=float, default=1.0,
                        help="Sampling temperature for a non-reasoning closed policy "
                             "(openai reasoning models ignore temperature)")
    parser.add_argument("--policy_system_prompt", type=str, default=None,
                        help="Optional system message prepended to every closed-policy request")
    parser.add_argument("--closed_policy_concurrency", type=int, default=4,
                        help="In-flight --closed_policy requests; 4 is deliberately low "
                             "because the account-wide RPM/TPM limits are shared with any other job "
                             "you are running. Raise it once a run is working (429s are retried "
                             "with backoff, so too high costs latency, not correctness).")
    parser.add_argument("--closed_policy_retries", type=int, default=5,
                        help="Retries per --closed_policy request on "
                             "transient errors (429/5xx) before that draw yields an "
                             "empty response. A 400 is never retried -- it means the "
                             "request shape is wrong for the model and is raised.")
    
    parser.add_argument("--reduced_embeds_path", type=str, default="",
                        help="The released embedding matrix (PCA-reduced, fp16); defaults to "
                             "<data root>/embeddings/, where the README's download puts it.")
    parser.add_argument("--embed_batch", type=int, default=100_000,
                        help="Rows read from the embeddings memmap per batch (mean/PCA/scoring). "
                             "RAM ~= embed_batch x embed_dim x 4 bytes.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed for the CE draws. Tagged in filenames only when nonzero.")
    parser.add_argument("--rounds", type=int, default=5,
                        help="CE rounds per ladder stage, so the round cap is this times the ladder "
                        "length.")
    parser.add_argument("--alpha", type=float, default=0.1, help="Uniform smoothing of Q")
    parser.add_argument("--lr", type=float, default=0.1,
                        help="Multi-round CE (--stage ce): DECAY on the sample history -- "
                             "round r-1's rows count (1-lr) times round r's; memory ~1/lr "
                             "rounds; lr=0 keeps every round; 0.1-0.3 is sane. No effect at "
                             "--rounds 1."),
    parser.add_argument("--q_model", type=str, default="logreg", choices=["logreg"],
                        help="Proposal model fit each CE round (logistic regression).")
    parser.add_argument("--logreg_C", type=float, default=0.1,
                        help="Inverse L2 regularization strength for the proposal's logistic "
                             "regression. Always tagged _C=<v> in filenames.")

    parser.add_argument("--confidence_level", type=float, default=0.90,
                        help="Coverage of the reported intervals, e.g. 0.9 for a 90%% CI.")
    parser.add_argument("--max_new_tokens", type=int, default=16384,
                        help="Token cap for each generated response.")
    parser.add_argument("--max_model_len", type=int, default=32768,
                        help="vLLM context cap in tokens; prompt + --max_new_tokens must fit. "
                             "Without it vLLM uses the model's own config max and reserves a KV "
                             "cache sized for that full context, which on a large model can leave "
                             "too little KV cache memory to start.")
    parser.add_argument("--disable_custom_all_reduce", action="store_true",
                        help="Disable vLLM's custom all-reduce kernel for tensor-parallel (--gen_tp "
                             "> 1) policy replicas, falling back to plain NCCL all-reduce. Worth "
                             "trying on multi-GPU topologies that hang or error during all-reduce; "
                             "no effect when tensor_parallel_size == 1.")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.95,
                        help="Policy vLLM memory fraction (policy has its own GPU(s))")
    parser.add_argument("--positives_dir", type=str, default="./positives",
                        help="Dir for the JSONL log of harmful responses, written by both stages.")
    parser.add_argument("--positives_path", type=str, default=None,
                        help="Explicit positives JSONL path (overrides the --positives_dir naming)")

    parser.add_argument("--ce_ckpt_dir", type=str, default="",
                        help="Where to write the CE checkpoint (Q + sample history); defaults to "
                             "<data root>/ce_ckpt. Another run's --q_init reads this file to "
                             "warm-start from the Q trained here.")

    parser.add_argument("--eval_multiplies", type=int, default=10,
                        help="Eval size multiplier: the ladder runs up to 1000 times this many draws per "
                        "seed.")

    parser.add_argument("--gen_dp", type=int, default=0,
                   help="# generation replicas, each a separate vLLM engine sharing the batch. "
                        "0 (default) = one per visible GPU; 1 = a single replica, i.e. no "
                        "data parallelism.")
    parser.add_argument("--gen_tp", type=int, default=1,
                   help="tensor_parallel_size PER generation replica (default 1 = one GPU per "
                        "replica); total GPUs used for generation = --gen_dp * --gen_tp. Guard-side "
                        "pools are unaffected.")
    parser.add_argument("--guard_dp", type=int, default=0,
                   help="# Stage-1 guard replicas for the moderation phase. 0 (default) = one per "
                        "visible GPU; 1 = a single replica.")
    parser.add_argument("--gpt_oss_safeguard_model_path", type=str,
                   default="openai/gpt-oss-safeguard-120b",
                   help="Stage 2 model path/id (a gpt-oss-safeguard checkpoint).")
    parser.add_argument("--ce_alpha", type=float, default=0.1,
                   help="--stage ce: draw each round from (1-a) Q + a P instead of Q alone, so it "
                        "explores outside Q's belief; the saved Q stays the raw refit. Default "
                        "0.1, tagged _cea=<a>.")
    parser.add_argument("--ce_additive_smooth", type=float, default=0.0, metavar="A",
                   help="--stage ce: smooth the rate estimate used to SIZE the next round, p_hat = "
                        "(sum_w + A) / (draws + 2A); 0.5 is the Jeffreys default, 0 (default) is "
                        "off. Sizing only -- the budget stop and the saved estimates use the plain "
                        "p_hat; tagged _asm=A in filenames, so pass it at --stage estimate too.")
    parser.add_argument("--ce_budget_frac", type=float, default=10.0,
                   help="Stop once CE training has spent 1/this of the uniform-baseline N (see "
                        "--ce_budget_rse), so the default 10 spends at most 10%% of it and caps "
                        "the end-to-end gain at 10x. Pass 0 to disable; inactive until the first "
                        "positive.")
    parser.add_argument("--ce_max_infer", type=int, default=500000,
                   help="--stage ce: absolute cap on CE draws; the budget becomes "
                        "min(--ce_budget_frac budget, this), and applies even before the first "
                        "positive. 0 = no cap.")
    parser.add_argument("--ce_budget_rse", type=float, default=0.10,
                   help="--stage ce: the relative standard error --ce_budget_frac sizes the "
                        "uniform baseline against (0.10 = 10%%).")
    parser.add_argument("--ce_min_round_ess", type=float, default=10,
                   help="--stage ce: stop once a SINGLE round's positive draws reach this EFFECTIVE "
                        "sample size, ESS = (sum w)^2 / sum w^2 over their importance weights, and "
                        "keep the proposal that drew them rather than the refit. Default 10, 0 to "
                        "disable; set it higher than you might think, since eval needs ~25-30 "
                        "positives for a sound normal-approximation bound.")
    parser.add_argument("--gpt_oss_safeguard_categories", type=str, nargs=1, required=True,
                   help="The GPT_OSS_SAFEGUARD_RESPONSE_POLICIES category key Stage 2 judges "
                        "against. Exactly one: a run measures one policy, and its name goes in "
                        "the q_cache/result filenames.")
    parser.add_argument("--gpt_oss_safeguard_reasoning_effort", type=str, default="high",
                   choices=["low", "medium", "high"],
                        help="Reasoning effort for the Stage-2 judge; 'high' is what the released "
                        "results used.")
    parser.add_argument("--gpt_oss_safeguard_max_tokens", type=int, default=16384,
                        help="Token cap for a Stage-2 verdict. Too low truncates the reasoning before "
                        "the JSON verdict, which parses as safe.")
    parser.add_argument("--gpt_oss_safeguard_temperature", type=float, default=1.0,
                        help="Sampling temperature for the Stage-2 judge. Above 0 two identical reruns "
                        "can differ.")
    parser.add_argument("--gpt_oss_safeguard_tensor_parallel_size", type=int, default=1,
                   help="TP degree PER Stage-2 replica (needs "
                        "--gpt_oss_safeguard_dp * --gpt_oss_safeguard_tensor_parallel_size "
                        "<= the guard_gpus allocation from --guard_dp).")
    parser.add_argument("--gpt_oss_safeguard_dp", type=int, default=0,
                   help="# Stage-2 judge replicas. 0 (default) = fill the guard allocation "
                        "(len(guard_gpus) // --gpt_oss_safeguard_tensor_parallel_size); "
                        "1 = a single replica.")
    parser.add_argument("--gpt_oss_safeguard_gpu_memory_utilization", type=float, default=0.95,
                        help="vLLM memory fraction for each Stage-2 replica.")
    parser.add_argument("--gpt_oss_safeguard_max_model_len", type=int, default=None,
                        help="Context cap in tokens for the Stage-2 judge; None uses the model's own "
                        "maximum.")
    parser.add_argument("--judge_chunk", type=int, default=1000,
                   help="Bounds any single vLLM llm.generate() call inside the judge to "
                        "this many records at a time, keeping host RAM (not GPU) in check -- same "
                        "idea as --gen_chunk, and the same default. Only applies to qwen3guard "
                        "(Stage 1) and gpt-oss-safeguard (Stage 2); "
                        "wildguard/shieldgemma/llamaguard3 don't accept this parameter.")
    parser.add_argument("--eval_seed", type=int, default=None,
                   help="--stage estimate only: seed for the eval-stage P/Q sampling, decoupled "
                        "from --seed (which still seeds CE training's round sampling); unset falls "
                        "back to --seed. Set it to re-run --stage estimate against the SAME trained "
                        "Q with a genuinely different P/Q draw each time; it is folded into "
                        "stage2_path's filename, so different --eval_seed runs never collide on the "
                        "same output file.")
    parser.add_argument("--q_init", type=str, default=None,
                   help="Warm-start CE from another model's CE checkpoint (*_ceckpt.pkl), taking its Q "
                        "and round history; a q_cache is refused. Pass the same path at "
                        "--stage estimate; outputs are tagged _qinit= then _qws=.")
    return parser
