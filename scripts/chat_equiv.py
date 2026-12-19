#!/usr/bin/env python3
"""Inference equivalence harness: run identical greedy chats on two GGUFs
(original and MORPH-rebuilt) and compare the outputs token-for-token.

Usage: chat_equiv.py <model.gguf> <tag> <outdir>
Writes <outdir>/<tag>_<i>.txt for each prompt.
"""
import os
import subprocess
import sys
import time

BIN = "/home/z/my-project/llama-bin/llama-completion"
PROMPTS = [
    ("id", 100, "Hello! Who are you, and what can you help me with?"),
    ("fib", 150, "Write a Python function that returns the nth Fibonacci "
                 "number using memoization."),
    ("train", 200, "A train leaves a station at 3:00 pm traveling at 60 "
                   "km/h. A second train leaves the same station at 4:00 pm "
                   "on the same track at 90 km/h. At what time does the "
                   "second train catch the first, and how far from the "
                   "station are they then?"),
]


def run(model, tag, outdir, npred, prompt):
    cmd = [BIN, "-m", model, "--temp", "0", "-n", str(npred),
           "-cnv", "-st", "-t", "2", "-p", prompt]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=npred * 4 + 240,
                           env={**os.environ,
                                "LD_LIBRARY_PATH": "/home/z/my-project/llama-bin"})
        out = r.stdout + r.stderr
        rc = r.returncode
    except subprocess.TimeoutExpired as e:
        out = ((e.stdout or b"").decode(errors="ignore") if isinstance(
            e.stdout, bytes) else (e.stdout or "")) + "[TIMEOUT]"
        rc = -9
    with open(os.path.join(outdir, f"{tag}.txt"), "w") as f:
        f.write(out)
    # extract the assistant turn (after the 'assistant' marker)
    lines = [l for l in out.splitlines()
             if not l.startswith(("0.", "I ", "W ")) and l.strip()]
    try:
        i = next(j for j, l in enumerate(lines) if l.strip() == "assistant")
        answer = "\n".join(lines[i + 1:])
    except StopIteration:
        answer = "[NO ASSISTANT TURN]"
    print(f"[{tag}] rc={rc} {time.time()-t0:.0f}s -> {outdir}/{tag}.txt")
    return answer


def main():
    model, tag, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    for i, (name, npred, prompt) in enumerate(PROMPTS):
        run(model, f"{tag}_{name}", outdir, npred, prompt)


if __name__ == "__main__":
    main()
