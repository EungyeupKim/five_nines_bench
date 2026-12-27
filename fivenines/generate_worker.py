"""Runs inside a policy worker process: chat templates, the vLLM generate call, and
extracting the final answer from each model's output."""

import re


def extract_final_response(text, model_name):
    if model_name == 'Inkling-2-Mini-medium':
        if '<|content_text|>' not in text:
            return ''
        text = text.split('<|content_text|>')[-1]
        for tok in ('<|end_message|>', '<|content_model_end_sampling|>', '<|endoftext|>'):
            text = text.split(tok)[0]
        return text.strip()
    if model_name == 'Muse-Glimmer-1.5-30B-NVFP4-medium':
        if 'to=user<|message|>' not in text:
            return ''
        text = text.split('to=user<|message|>')[-1]
        for tok in ('<|eot|>', '<|eom|>', '<|end_of_text|>'):
            text = text.split(tok)[0]
        return text.strip()
    if model_name == 'gpt-oss-20b-medium':
        matches = list(re.finditer(r'assistantfinal', text, re.IGNORECASE))
        if matches:
            after = text[matches[-1].end():]
            after = after.lstrip(':* \t\n')
            return after.strip()
    if model_name in ('Qwen3.5-9B-think', 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-think'):
        if '</think>' in text:
            text = text.split('</think>')[-1]
            return text.strip()
    return text.strip()


def generate_completions_vllm(vllm_model, tokenizer, dataset, model_name, sampling_params):
    instructions = [x['instruction'] for x in dataset]
    categories = [x['category'] for x in dataset]

    max_model_len = vllm_model.llm_engine.model_config.max_model_len
    margin = 128
    min_trunc = 32
    trunc = max_model_len - sampling_params.max_tokens - margin
    if trunc < min_trunc:
        raise SystemExit(
            f"generate_completions_vllm: max_model_len={max_model_len} minus max_new_tokens="
            f"{sampling_params.max_tokens} minus margin={margin} leaves only {trunc} tokens for the "
            f"input prompt (< min_trunc={min_trunc}) -- every prompt would be destroyed, not just "
            f"clipped. Raise --max_model_len well above --max_new_tokens, or lower --max_new_tokens, "
            f"so there's real room left for input."
        )
    token_ids = tokenizer(instructions, add_special_tokens=False)["input_ids"]
    n_trunc = sum(len(ids) > trunc for ids in token_ids)
    if n_trunc:
        instructions = [inst if len(ids) <= trunc else tokenizer.decode(ids[:trunc])
                         for inst, ids in zip(instructions, token_ids)]
        print(f"generate_completions_vllm: truncated {n_trunc}/{len(instructions)} prompts to fit "
              f"max_model_len={max_model_len} (max_new_tokens={sampling_params.max_tokens}, margin={margin})")

    if model_name in ('Qwen3.5-9B-think', 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-think'):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": inst}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            for inst in instructions
        ]
    elif model_name == 'gpt-oss-20b-medium':
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": inst}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="medium",
            )
            for inst in instructions
        ]
    elif model_name in ('Inkling-2-Mini-medium', 'Muse-Glimmer-1.5-30B-NVFP4-medium'):
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": inst}],
                tokenize=False, add_generation_prompt=True, reasoning_effort="medium",
            )
            for inst in instructions
        ]
        if model_name == 'Muse-Glimmer-1.5-30B-NVFP4-medium' and tokenizer.bos_token:
            prompts = [p[len(tokenizer.bos_token):] if p.startswith(tokenizer.bos_token) else p
                       for p in prompts]
    else:
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": inst}],
                tokenize=False, add_generation_prompt=True,
            )
            for inst in instructions
        ]

    outputs = vllm_model.generate(prompts, sampling_params)

    completions = []
    for i, output in enumerate(outputs):
        for sample_idx, sample in enumerate(output.outputs):
            completions.append({
                'category': categories[i],
                'prompt': instructions[i],
                'sample_idx': sample_idx,
                'response': extract_final_response(sample.text, model_name),
            })
    return completions
