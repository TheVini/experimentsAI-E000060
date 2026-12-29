"""Local LLM helper (vLLM), deterministic greedy decoding. Two models: Qwen2.5-7B-Instruct-AWQ (as E000022) and Phi-4-mini-instruct (MIT)."""
MODELS = {"qwen": ("Qwen/Qwen2.5-7B-Instruct-AWQ", "half"), "phi": ("microsoft/Phi-4-mini-instruct", "bfloat16")}
SYSTEM = "You answer questions about a tool output. Reply with the requested facts only, no explanation."


def load(key, max_len=7680, prefix_caching=True):
    from vllm import LLM
    name, dtype = MODELS[key]
    big = key == "phi"      # 7.2 GiB of bf16 weights: higher memory share and no CUDA graphs so that the KV cache fits in 12 GB
    return LLM(model=name, dtype=dtype, max_model_len=max_len, gpu_memory_utilization=0.90 if big else 0.85,
               enable_prefix_caching=prefix_caching, seed=0, enforce_eager=big)


def chat(llm, prompts, max_tokens=96, system=None):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    msgs = [[{"role": "system", "content": system or SYSTEM}, {"role": "user", "content": p}] for p in prompts]
    return [o.outputs[0].text for o in llm.chat(msgs, sp)]
