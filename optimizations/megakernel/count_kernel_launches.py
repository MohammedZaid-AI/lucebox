"""Count real GPU kernel launches per generated word.

Compares the fused megakernel (Decoder.step) against plain PyTorch
HuggingFace generation, using torch's built in profiler to count actual
CUDA kernel launches, not an estimate.
"""
import json
import tempfile
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import Decoder, _half_dtype

MODEL_NAME = "Qwen/Qwen3.5-0.8B"


def count_kernel_launches(fn, warmup=3):
    """Run fn() `warmup` times to warm up the GPU, then run it once more
    inside a profiler and return how many real CUDA kernel launches
    that single call produced."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],
    ) as prof:
        fn()
        torch.cuda.synchronize()

    # Dump the trace and count events tagged "kernel" — these are the
    # actual individual GPU kernel launches, one line per launch.
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        trace_path = f.name
    prof.export_chrome_trace(trace_path)
    with open(trace_path) as f:
        trace = json.load(f)
    os.remove(trace_path)

    kernel_events = [e for e in trace["traceEvents"] if e.get("cat") == "kernel"]
    return len(kernel_events)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    prompt_ids = tok.encode("The weather today is", add_special_tokens=True)

    print("=== Fused megakernel ===")
    dec = Decoder(verbose=False)
    for tid in prompt_ids[:-1]:
        dec.step(tid)
    next_id = [prompt_ids[-1]]

    def megakernel_step():
        next_id[0] = dec.step(next_id[0])

    mega_count = count_kernel_launches(megakernel_step)
    print(f"Kernel launches for one word: {mega_count}")
    del dec
    torch.cuda.empty_cache()

    print("\n=== Plain PyTorch HuggingFace ===")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=_half_dtype(), device_map="cuda")
    model.eval()
    input_ids = torch.tensor([prompt_ids], device="cuda")
    with torch.no_grad():
        out = model(input_ids, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1:].argmax(-1)

    def plain_step():
        nonlocal past, next_tok
        with torch.no_grad():
            out = model(next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:].argmax(-1)

    plain_count = count_kernel_launches(plain_step)
    print(f"Kernel launches for one word: {plain_count}")

    print(f"\nFused megakernel uses {plain_count / max(mega_count, 1):.0f}x fewer kernel launches per word.")


if __name__ == "__main__":
    main()