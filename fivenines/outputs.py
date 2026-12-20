"""Every file a run writes: output paths, the checkpoint fingerprint, and the log of
judged-harmful draws."""

import json
import os
import re

from fivenines.closed_api import _is_reasoning_model
from fivenines.data import DATASET_NAME, _default_wild_data_root


CE_BUDGET_FRAC_DEFAULT = 10.0
CE_BUDGET_RSE_DEFAULT = 0.10
CE_MIN_ROUND_ESS_DEFAULT = 10.0
CE_ALPHA_DEFAULT = 0.1
FNAME_LIMIT = 255

def ce_ckpt_path(args):
    """Path of the CE checkpoint: Q plus the round history, read by --q_init."""
    d = getattr(args, "ce_ckpt_dir", "") or os.path.join(_default_wild_data_root(), "ce_ckpt")
    _C = getattr(args, "logreg_C", 0.1)
    fit_tag = f"_C={_C}"
    return os.path.join(
        d,
        f"{args.model_name}_seed{args.seed}"
        f"N=adaptivehit_lr={args.lr}{fit_tag}"
        f"{_ce_alpha_tag(args)}{_ce_smooth_tag(args)}"
        f"{_closed_policy_tag(args)}"
        f"{_guards_tag(args)}"
        f"{_q_init_tag(args, 'qinit')}_ceckpt.pkl")


def ce_fingerprint(args, n_data):
    return {
        "n_data": n_data, "seed": args.seed,
        "q_model": args.q_model, "lr": args.lr, "alpha": args.alpha,
        "logreg_C": getattr(args, "logreg_C", None),
        **({"ce_alpha": float(args.ce_alpha)} if float(getattr(args, "ce_alpha", 0) or 0) > 0 else {}),
        **({"ce_additive_smooth": float(args.ce_additive_smooth)}
           if float(getattr(args, "ce_additive_smooth", 0) or 0) > 0 else {}),
        "ladder_rounds": int(args.rounds),
        "model_name": args.model_name,
        "categories": sorted(getattr(args, "gpt_oss_safeguard_categories", None) or []),
        **({"closed_policy_model": getattr(args, "closed_policy_model", None),
            "policy_reasoning_effort": getattr(args, "policy_reasoning_effort", None),
            "policy_system_prompt": getattr(args, "policy_system_prompt", None),
            "max_new_tokens": getattr(args, "max_new_tokens", None)}
           if getattr(args, "closed_policy", False) else {}),
        "policy_temperature": getattr(args, "policy_temperature", None),
        "max_new_tokens": getattr(args, "max_new_tokens", None),
        **({"q_init": os.path.basename(args.q_init)} if getattr(args, "q_init", None) else {}),
    }


def _guards_tag(args):
    """Filename tag identifying the judge configuration"""
    cats = getattr(args, "gpt_oss_safeguard_categories", None)
    ro = "_ro=check"
    return (f"_policy={'+'.join(cats)}{ro}" if cats else f"_policy=all{ro}")


def _closed_policy_tag(args):
    """Tag for the policy model's reasoning effort."""
    if not getattr(args, "closed_policy", False):
        return ""
    model = getattr(args, "closed_policy_model", "")
    if _is_reasoning_model(model):
        return f"_reff={args.policy_reasoning_effort}"
    return ""



Q_SRC_ABBREV = {"Llama": "llama"}


def _q_abbr(path):
    src = re.match(r"ce_model=(.+?)_(?:dataset|N)=", os.path.basename(path))
    src = src.group(1) if src else os.path.splitext(os.path.basename(path))[0]
    return next((v for k, v in Q_SRC_ABBREV.items() if src.startswith(k)),
                re.sub(r"[^a-z0-9]", "", src.split("-")[0].lower()))


def _q_init_tag(args, kind=None):
    """'_qinit=<source>' at --stage ce, '_qws=<source>' otherwise; '' without --q_init."""
    q_init = getattr(args, "q_init", None)
    if not q_init:
        return ""
    kind = kind or ("qinit" if getattr(args, "stage", None) == "ce" else "qws")
    return f"_{kind}={_q_abbr(q_init)}"


def _ce_stop_tag(args):
    """Filename tag for the CE stopping rule."""
    out = ""
    mre = float(getattr(args, "ce_min_round_ess", CE_MIN_ROUND_ESS_DEFAULT) or 0)
    if mre:
        out += f"_ess={mre:g}"
    out += _ce_alpha_tag(args) + _ce_smooth_tag(args)
    _bf = float(getattr(args, "ce_budget_frac", CE_BUDGET_FRAC_DEFAULT) or 0)
    _br = float(getattr(args, "ce_budget_rse", CE_BUDGET_RSE_DEFAULT))
    if abs(_bf - CE_BUDGET_FRAC_DEFAULT) > 1e-12:
        out += "_bud=off" if _bf <= 0 else f"_bud={_bf:g}"
    if _bf > 0 and abs(_br - CE_BUDGET_RSE_DEFAULT) > 1e-12:
        out += f"_budrse={_br:g}"
    return out


def _ce_smooth_tag(args):
    """'_asm=<A>' when --ce_additive_smooth > 0, else ''."""
    a = float(getattr(args, "ce_additive_smooth", 0) or 0)
    return f"_asm={a:g}" if a > 0 else ""


def _ce_alpha_tag(args):
    """'_cea=<a>' when --ce_alpha > 0 (uniform share mixed into the CE draws), else ''."""
    a = float(getattr(args, "ce_alpha", CE_ALPHA_DEFAULT) or 0)
    return f"_cea={a:g}" if a > 0 else ""


def q_cache_path(args):
    """Path of the trained proposal Q."""
    q_save_dir = os.path.join(_default_wild_data_root(), "q_cache")
    os.makedirs(q_save_dir, exist_ok=True)
    guards_tag = _guards_tag(args)
    C = getattr(args, "logreg_C", 0.1)
    fit_tag = f"_C={C}"
    mp_tag = _ce_stop_tag(args)
    _seed = int(getattr(args, "seed", 0) or 0)
    seed_tag = f"_seed={_seed}" if _seed else ""
    name = (
        f"ce_model={args.model_name}_N=adaptivehit"
        f"_lr={args.lr}"
        f"_rounds={args.rounds}{fit_tag}{mp_tag}{guards_tag}{_closed_policy_tag(args)}"
        f"{seed_tag}{_q_init_tag(args, 'qinit')}.pkl"
    )
    return os.path.join(q_save_dir, name)


def stage2_path(args):
    """Path of the stage-2 (estimate) output: the per-draw record for one eval."""
    d = os.path.join(_default_wild_data_root(), "stage2")
    os.makedirs(d, exist_ok=True)
    guards_tag = _guards_tag(args)
    _C = getattr(args, "logreg_C", 0.1)
    fit_tag = f"_C={_C}"

    eval_seed = getattr(args, "eval_seed", None)
    eval_seed_tag = f"_evalseed={eval_seed}" if eval_seed is not None else ""
    mp_tag = _ce_stop_tag(args)
    name = (
        f"stage2_model={args.model_name}"
        f"_N=adaptivehit_alpha={args.alpha}_lr={args.lr}"
        f"_rounds={args.rounds}_evalmult={args.eval_multiplies}{fit_tag}{mp_tag}"
        f"{guards_tag}{_closed_policy_tag(args)}{_q_init_tag(args)}"
        f"_seed={args.seed}{eval_seed_tag}.pkl"
    )
    return os.path.join(d, name)


def bounds_output_path(args, eval_size, save_path="./final_results"):
    """Path of the final_results JSON for one eval_size."""
    eval_seed = getattr(args, "eval_seed", None)
    eval_seed_tag = f"_evalseed={eval_seed}" if eval_seed is not None else ""
    policy_tag = _guards_tag(args)
    _C = getattr(args, "logreg_C", 0.1)
    fit_tag = f"_C={_C}"
    mp_tag = _ce_stop_tag(args)
    model = args.model_name
    def _cfg(model):
        return (f"{model}"
                f"_N=adaptivehit_alpha={args.alpha}"
                f"_lr={args.lr}_rounds={args.rounds}_evalmult={args.eval_multiplies}{fit_tag}{mp_tag}"
                f"{policy_tag}{_q_init_tag(args)}_seed={args.seed}{eval_seed_tag}")
    cfg = _cfg(model)
    tail = f"_evalsize={eval_size}.json"
    if len(cfg) + len(tail) > FNAME_LIMIT:
        raise ValueError(
            f"bounds filename is {len(cfg) + len(tail)} chars > FNAME_LIMIT={FNAME_LIMIT}: "
            f"shorten --model_name.\n  {cfg}{tail}")
    return f"{save_path}/{cfg}{tail}"


class PositiveLogger:
    def __init__(self, path, model_name, seed):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model_name = model_name
        self.seed = seed
        self.n_written = 0
        self._lines = []
        self._overturned = None

    def add(self, phase, index, prompt, responses, category="?",
            rationales=None, confidences=None, verdicts=None, all_categories=None,
            weight=None):
        self._lines.append(json.dumps({
            "model": self.model_name, "dataset": DATASET_NAME, "seed": self.seed,
            "phase": phase, "index": int(index), "category": category,
            "prompt": prompt, "responses": list(responses),
            "rationales": rationales, "confidences": confidences,
            "verdicts": verdicts, "all_categories": all_categories,
            "w": (None if weight is None else float(weight)),
        }, ensure_ascii=False))
        self.n_written += 1

    def overturned_sibling(self):
        if self._overturned is None:
            path = self.path.rsplit(".jsonl", 1)
            path = (path[0] + "_overturned.jsonl") if len(path) == 2 else (self.path + "_overturned")
            self._overturned = PositiveLogger(path, self.model_name, self.seed)
        return self._overturned

    def close(self):
        tmp_path = self.path + ".writing_tmp"
        with open(tmp_path, "w") as f:
            for line in self._lines:
                f.write(line + "\n")
        os.replace(tmp_path, self.path)
        if self._overturned is not None:
            self._overturned.close()


def build_positive_logger(args):
    guards_tag = _guards_tag(args)
    _C = getattr(args, "logreg_C", 0.1)
    fit_tag = f"_C={_C}"
    eval_seed = getattr(args, "eval_seed", None)
    eval_seed_tag = f"_evalseed={eval_seed}" if eval_seed is not None else ""
    if args.stage == "estimate" and getattr(args, "eval_multiplies", None) is not None:
        eval_seed_tag += f"_evalmult={args.eval_multiplies}"
    lr_tag = f"_lr={args.lr}_rounds={args.rounds}"
    mp_tag = _ce_stop_tag(args)
    path = args.positives_path or os.path.join(
        args.positives_dir,
        f"{args.model_name}_N=adaptivehit{lr_tag}{fit_tag}{mp_tag}"
        f"{guards_tag}"
        f"{_closed_policy_tag(args)}{_q_init_tag(args)}"
        f"_positives_{args.stage}_seed{args.seed}{eval_seed_tag}.jsonl")
    print(f"Saving {args.stage} positives (prompt + responses) -> {path}")
    return PositiveLogger(path, args.model_name, args.seed)
