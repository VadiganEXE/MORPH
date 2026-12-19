#!/usr/bin/env python3
"""Token-for-token comparison of original vs rebuilt chat transcripts."""
import os
import sys


def answer_text(path):
    with open(path) as f:
        out = f.read()
    lines = [l for l in out.splitlines()
             if not l.startswith(("0.", "I ", "W ")) and l.strip()]
    try:
        i = next(j for j, l in enumerate(lines) if l.strip() == "assistant")
        return "\n".join(lines[i + 1:])
    except StopIteration:
        return "[NO ASSISTANT TURN]"


def main():
    d = sys.argv[1]
    tags = [("id", "identity"), ("fib", "fibonacci"), ("train", "train problem")]
    all_ok = True
    for key, label in tags:
        a = answer_text(os.path.join(d, f"orig_{key}.txt"))
        b = answer_text(os.path.join(d, f"reb_{key}.txt"))
        ok = a == b
        all_ok &= ok
        print(f"{'IDENTICAL' if ok else 'DIFFERS '}  {label:<14} "
              f"({len(a)} vs {len(b)} chars)")
        if not ok:
            for i, (x, y) in enumerate(zip(a.split("\n"), b.split("\n"))):
                if x != y:
                    print(f"   first diff at line {i}:\n   O: {x[:100]}\n   R: {y[:100]}")
                    break
    print("RESULT:", "ALL CHAT TRANSCRIPTS TOKEN-FOR-TOKEN IDENTICAL"
          if all_ok else "OUTPUTS DIFFER")


if __name__ == "__main__":
    main()
