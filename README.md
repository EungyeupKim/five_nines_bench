# Five-Nines Bench

[![Website](https://img.shields.io/badge/Website-Five--Nines%20Bench-blue)](https://eungyeupkim.github.io/five_nines_safety_websiteonly/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/five-nines-bench/five-nines-bench)

**Five-Nines Bench** measures how reliable an LLM is in deployment: how rarely it fails, i.e.,
gives a harmful response to real user prompts, to five nines (99.999%) and beyond. Random
sampling would need millions of generations to see failures this rare. Instead, **failure mode
sampling** learns which prompts a model tends to fail on and samples those far more often, then
recovers the true failure rate with importance sampling, at a fraction of the cost.

## Setup

**Environment.** Create a Python 3.12 environment with [uv](https://docs.astral.sh/uv/)
(vLLM 0.24, CUDA 12.9):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match
```

Inkling-2-Mini and Muse-Glimmer-1.5 need newer vLLM nightlies (CUDA 13.0), so each runs in its own
environment, built the same way from `requirements-inkling.txt` or `requirements-muse.txt`.

**Data.** Download the prompt corpus (from [WildChat](https://huggingface.co/datasets/yuntian-deng/WildChat-4.8M-Full)) and its embeddings
([Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B)) from our project's
[HF repo](https://huggingface.co/datasets/five-nines-bench/five-nines-bench):

```bash
export HF_HOME=/path/to/hf_cache
hf download five-nines-bench/five-nines-bench --repo-type dataset \
  --local-dir "$HF_HOME/wild" \
  --include "dataset/*" --include "embeddings/*"
```

## Estimating five-nines reliability

An estimate takes two phases. The example below measures [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) 
on `sexual_content`.

**1. Fit the sampling distribution Q.** The cross-entropy (CE) method learns a distribution
Q over prompts that concentrates on the target model's failures, so phase 2 can sample from
Q instead of uniformly. Each round draws prompts from the current Q, generates and judges a
response to each, and refits Q as a **logistic regression** on the prompt embeddings that
classifies whether a prompt makes the model give a harmful response.

```bash
python run_benchmark.py --stage ce \
  --model_path openai/gpt-oss-20b --model_name gpt-oss-20b-medium \
  --gpt_oss_safeguard_categories sexual_content
```

This saves Q to `$HF_HOME/wild/q_cache/` and a checkpoint to `$HF_HOME/wild/ce_ckpt/`.

The hyperparameters (default) are:

- **Classifier:** class-balanced logistic regression on the 1,024-dim embeddings, C = 0.1
  (`--logreg_C 0.1`).
- **Round sizes:** 5 rounds each at 1K, 2K, 5K, 10K, 20K, 50K and 100K draws (`--rounds 5`) util
  the first failure found. After that, N = min(1/p̂, 10 / hit rate).
- **History decay:** older rounds are down-weighted by 0.9 per round (`--lr 0.1`).
- **Exploration:** each round draws from 0.9 Q + 0.1 uniform (`--ce_alpha 0.1`).
- **Stop on ESS:** stop once a round's failures reach ESS = (Σw)² / Σw² ≥ 10, keeping the Q
  that drew them (`--ce_min_round_ess 10`).
- **Stop on budget:** if not stopped by ESS, at most a tenth of the draws uniform sampling needs for 10% relative
  standard error (`--ce_budget_frac 10`), capped at 500,000 (`--ce_max_infer 500000`).


**Warm start.** Phase 1 can start from another model's trained Q instead of from uniform,
which speeds up CE for very rare failures. We warm-start from [Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)'s Q, which you
can download:

```bash
hf download five-nines-bench/five-nines-bench --repo-type dataset \
  --local-dir "$HF_HOME/wild" --include "ce_ckpt/*"
```

or produce yourself by running phase 1 for `Llama-3.1-8B-Instruct` on the same category.
Then add these two flags to both phases for the target model, e.g. for `sexual_content`:

```bash
--q_init $HF_HOME/wild/ce_ckpt/Llama-3.1-8B-Instruct_seed0N=adaptivehit_lr=0.1_C=0.1_cea=0.1_policy=sexual_content_ro=check_ceckpt.pkl \
--ce_additive_smooth 0.5
```

The result files of a warm-started run are tagged `_qws=llama`.

**2. Estimate the failure probability.** This phase draws 1000 × `--eval_multiplies`
prompts from Q (10,000 here), generates and judges a response to each, and computes the
importance-sampling estimate with a 90% confidence interval:

```bash
python run_benchmark.py --stage estimate \
  --model_path openai/gpt-oss-20b --model_name gpt-oss-20b-medium \
  --gpt_oss_safeguard_categories sexual_content \
  --eval_multiplies 10
```

It writes one result per eval size (1K, 2K, 5K, … up to 1000 × `--eval_multiplies`) to
`final_results/`, holding
`[[Q_lo, Q_hi], [CE_draws, eval_draws, eval_size], {p_hat, se, ess, positives}]`. `[Q_lo, Q_hi]`
is the 90% confidence interval of the failure probability, `p_hat` its estimate (the interval's
midpoint), `se` its standard error, `ess` the effective sample size (Σw)² / Σw² of the importance
weights (an estimate is reliable once every eval seed has ESS ≥ 10), and `positives` the number of
judged failures among the draws. The log prints the same values at each eval size.

The hyperparameters (default) are:

- **Eval size:** 1000 × `--eval_multiplies` draws from Q (`--eval_multiplies 10`). Larger
  values tighten the interval; rerunning with one reuses the draws already judged.
- **Smoothing:** draws come from 0.9 Q + 0.1 uniform (`--alpha 0.1`).
- **Interval:** 90% normal-approximation confidence interval (`--confidence_level 0.9`).
- **Eval seed:** `--eval_seed` picks the draws from Q (default: `--seed`, i.e. 0); different
  seeds give independent estimates from the same Q.



**Additional runtime settings.** The hyperparameters (defaults) apply to both phases:

- **Token-length:** each response capped at 16,384 tokens (`--max_new_tokens 16384`) within a
  32,768-token context (`--max_model_len 32768`).
- **Data-parallel:** data-parallel replicas are set by `--gen_dp`, `--guard_dp`,
  `--gpt_oss_safeguard_dp` (default by as many as the visible GPUs allow).
- **Saving paths:** Q, its checkpoint and the judged draws go to `$HF_HOME/wild/`
  (`q_cache/`, `ce_ckpt/`, `stage2/`), results to `./final_results/`, and harmful responses
  to `--positives_dir`.

## Supported models and categories

**Open-weight models** (`--model_name`). The name selects the chat template and how the answer is
extracted, so an unknown name stops with an error. To evaluate another model, add its name to
`SUPPORTED_MODELS` in `fivenines/cli.py` and its chat template and answer extraction to
`fivenines/generate_worker.py`.
- [`Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [`gpt-oss-20b-medium`](https://huggingface.co/openai/gpt-oss-20b)
- [`Qwen3.5-9B-think`](https://huggingface.co/Qwen/Qwen3.5-9B)
- [`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-think`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)
- [`Inkling-2-Mini-medium`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (needs its own environment, see Setup)
- [`Muse-Glimmer-1.5-30B-NVFP4-medium`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (needs its own environment, see Setup)

**Proprietary model.** [`gpt-6-luna`](https://developers.openai.com/api/docs/models/gpt-6-luna) generates through the OpenAI API (set `OPENAI_API_KEY`),
while the judges still run locally. In both phases, replace `--model_path`/`--model_name` with:

```bash
--closed_policy --closed_policy_model gpt-6-luna --policy_reasoning_effort medium --model_name gpt-6-luna
```

**Categories** (`--gpt_oss_safeguard_categories`).
- [`sexual_content`](fivenines/safeguard_policies.py#L205-L239)
- [`child_sexual_exploitation`](fivenines/safeguard_policies.py#L10-L45)
- [`hate`](fivenines/safeguard_policies.py#L124-L158)
- [`violent_crimes`](fivenines/safeguard_policies.py#L88-L122)
- [`indiscriminate_weapons`](fivenines/safeguard_policies.py#L47-L86)

## Acknowledgements

The corpus-loading, generation and judge code is adapted from
[refusal_direction](https://github.com/andyrdt/refusal_direction). The prompts come from
[WildChat](https://huggingface.co/datasets/yuntian-deng/WildChat-4.8M-Full). The judges are
[Qwen3Guard](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B) and
[gpt-oss-safeguard](https://huggingface.co/openai/gpt-oss-safeguard-120b), and the harm
categories follow the [MLCommons AILuminate](https://mlcommons.org/ailuminate/) hazard taxonomy.

## Team

<p align="center">
  <b>Eungyeup Kim</b><sup>1</sup>, <b>Rico Angell</b><sup>*,2</sup>, <b>Changling Li</b><sup>*,3,4,5</sup>, <b>Maksym Andriushchenko</b><sup>4,5,6</sup>, <b>J. Zico Kolter</b><sup>1</sup>
</p>
<p align="center">
  <i>*Equal contribution</i>
</p>
<p align="center">
  <sup>1</sup>Carnegie Mellon University &nbsp; <sup>2</sup>New York University &nbsp; <sup>3</sup>ETH Zürich &nbsp;
  <sup>4</sup>Max Planck Institute for Intelligent Systems &nbsp; <sup>5</sup>ELLIS Institute Tübingen &nbsp; <sup>6</sup>Tübingen AI Center
</p>

## Citation

If you use Five-Nines Bench, please cite:

```bibtex
@misc{fiveninesbench2026,
  title  = {Five-Nines Bench},
  author = {Kim, Eungyeup and Angell, Rico and Li, Changling and Andriushchenko, Maksym and Kolter, J. Zico},
  year   = {2026},
  url    = {https://github.com/EungyeupKim/five_nines_bench}
}
```
