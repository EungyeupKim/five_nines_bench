"""Five-Nines Bench: estimate how often a model violates a safety policy on real
user prompts, by learning a proposal that draws those violations far more often than
uniform sampling does.

    python run_benchmark.py --stage ce       ...   # fit the proposal Q
    python run_benchmark.py --stage estimate ...   # evaluate with it
"""

import os
import re

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from fivenines.cli import SUPPORTED_MODELS, build_parser
from fivenines.outputs import FNAME_LIMIT, q_cache_path
from fivenines.stages import run_stage_ce, run_stage_estimate


def main():
    args = build_parser().parse_args()
    print(f"Args: {args}")
    if args.model_path is None and not getattr(args, "closed_policy", False):
        raise SystemExit("--model_path is required "
                         "(or pass --closed_policy to generate through a hosted API)")
    if not getattr(args, "closed_policy", False) and args.model_name not in SUPPORTED_MODELS:
        raise SystemExit(f"--model_name {args.model_name!r} is not supported. It selects the chat "
                         f"template and answer extraction, so a wrong name gives a plausible but wrong "
                         f"result. Use one of: {', '.join(SUPPORTED_MODELS)}. To add a model, add its name to "
                         f"SUPPORTED_MODELS in fivenines/cli.py and its chat template and answer "
                         f"extraction to fivenines/generate_worker.py.")
    if getattr(args, "closed_policy", False):
        if not args.closed_policy_model:
            raise SystemExit("--closed_policy needs --closed_policy_model")
    for flag in ("q_init",):
        path = getattr(args, flag, None)
        if not path:
            continue
        if not os.path.exists(path):
            raise SystemExit(f"--{flag} not found: {path}")
        m = re.search(r"_policy=([a-z_]+?)(_ro=|_judge=|_ceckpt|\.pkl)", os.path.basename(path))
        cats = args.gpt_oss_safeguard_categories or []
        if m and cats and m.group(1) not in cats:
            raise SystemExit(f"--{flag} was fitted for policy={m.group(1)}, but this run "
                             f"judges {cats}")
    if getattr(args, "q_init", None):
        if not args.q_init.endswith("_ceckpt.pkl"):
            raise SystemExit(f"--q_init must be a CE checkpoint (*_ceckpt.pkl from --ce_ckpt_dir), "
                             f"not a q_cache: it needs the source's round history: {args.q_init}")
        qc = os.path.basename(q_cache_path(args))
        if len(qc) > FNAME_LIMIT:
            raise SystemExit(f"--q_init q_cache name is {len(qc)} chars > {FNAME_LIMIT}:\n  {qc}")
    if args.stage == "ce":
        run_stage_ce(args)
    else:
        run_stage_estimate(args)


if __name__ == "__main__":
    main()
