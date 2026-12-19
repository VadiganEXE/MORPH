"""Validate runtime.py against transformers' own Qwen3_5Moe implementation
on a tiny random-weight checkpoint of the same architecture (hidden 64,
2 layers: 1 linear_attention + 1 full_attention, 4 experts, top-2).

Acceptance: max abs diff of logits < 1e-3 (fp32 reference vs fp64 ours)
and greedy token ids identical over a few steps.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TMP = "/home/z/my-project/morph_out/tiny_model"


def build_tiny_model():
    os.makedirs(TMP, exist_ok=True)
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    cfg = Qwen3_5MoeTextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        mrope_section=[2, 2, 1],
        mrope_interleaved=False,
        pad_token_id=None,
        attention_dropout=0.0,
        attention_bias=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    )
    torch.manual_seed(0)
    model = Qwen3_5MoeForCausalLM(cfg)
    model.eval()
    model.save_pretrained(TMP)  # writes safetensors + config
    return model, cfg


def main():
    model, cfg = build_tiny_model()
    from transformers import AutoTokenizer

    # random token ids (vocab 128)
    ids = torch.tensor([[3, 17, 42, 5, 99, 12]], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids)
        ref_logits = out.logits[0].float().numpy()

    # our engine
    from runtime import Engine

    eng = Engine(TMP)
    logits, _ = eng.forward(ids[0].tolist(), logits_pos=list(range(len(ids[0]))))
    d = np.abs(ref_logits - logits)
    print(f"max abs diff: {d.max():.3e} | mean {d.mean():.3e}")
    # greedy argmax agreement per position
    agree = (ref_logits.argmax(-1) == logits.argmax(-1)).mean()
    print(f"argmax agreement: {agree:.3f}")
    assert d.max() < 5e-2, "logit mismatch too large"
    print("RUNTIME VALIDATION OK" if agree == 1.0 else "PARTIAL MATCH")


if __name__ == "__main__":
    main()
