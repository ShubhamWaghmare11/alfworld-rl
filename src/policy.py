"""Policies: a function that takes a list of chat-message lists and returns one text per list.

Backends: vLLM (fast, batched), transformers (fallback), random (no GPU, for testing the pipeline).
"""
import random
import re


def _prompts(msgs_list, tok, prefill_think, template_kw):
    out = []
    for m in msgs_list:
        p = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **template_kw)
        out.append(p + ("<think>" if prefill_think else ""))
    return out


def random_policy():
    """Picks a random valid action. Useful to test the whole pipeline without a GPU."""
    def policy_batch(msgs_list):
        texts = []
        for m in msgs_list:
            valid = re.findall(r"^- (.+)$", m[-1]["content"].split("Valid actions (one per line):")[-1], re.M)
            texts.append(f"<think>random</think><action>{random.choice(valid)}</action>")
        return texts
    return policy_batch


def load_policy(model, backend="auto", prefill_think=True, template_kw=None, repetition_penalty=1.0,
                max_new_tokens=384, temperature=0.0, max_model_len=8192, gpu_memory_utilization=0.85):
    """Returns (policy_batch, backend_name). temperature=0 means greedy."""
    template_kw = template_kw or {}
    if backend == "random":
        return random_policy(), "random"

    import torch
    dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"   # T4 has no proper bf16
    prefix = "<think>" if prefill_think else ""

    if backend in ("auto", "vllm"):
        try:
            from vllm import LLM, SamplingParams
            llm = LLM(model=model, dtype=dtype, gpu_memory_utilization=gpu_memory_utilization,
                      max_model_len=max_model_len, enable_prefix_caching=True)
            tok = llm.get_tokenizer()
            sp = SamplingParams(temperature=temperature, max_tokens=max_new_tokens,
                                repetition_penalty=repetition_penalty,
                                stop=["</action>"], include_stop_str_in_output=True)

            def policy_batch(msgs_list):
                outs = llm.generate(_prompts(msgs_list, tok, prefill_think, template_kw), sp, use_tqdm=False)
                texts = []
                for o in outs:
                    t = o.outputs[0].text
                    if o.outputs[0].stop_reason == "</action>" and not t.rstrip().endswith("</action>"):
                        t += "</action>"
                    texts.append(prefix + t)
                return texts
            return policy_batch, "vllm"
        except Exception as e:
            if backend == "vllm":
                raise
            print("vLLM not usable, falling back to transformers:", repr(e)[:200])

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype), device_map="cuda").eval()

    @torch.no_grad()
    def policy_batch(msgs_list):
        enc = tok(_prompts(msgs_list, tok, prefill_think, template_kw), return_tensors="pt", padding=True).to("cuda")
        sampling = dict(do_sample=True, temperature=temperature) if temperature > 0 else \
            dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        out = lm.generate(**enc, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
                          pad_token_id=tok.pad_token_id or tok.eos_token_id,
                          stop_strings=["</action>"], tokenizer=tok, **sampling)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return [prefix + t for t in texts]
    return policy_batch, "transformers"
