"""SCP-Diff FrozenOpenCLIPEmbedder adapter for open-clip-torch 4.x.

The upstream SCP-Diff encoder assumes an L,B,C sequence layout, whereas
open-clip-torch 4.2.2 residual attention blocks expect B,L,C.  This adapter
preserves the original penultimate-layer selection and layer norm but removes
only the obsolete permutations. It does not initialize or change weights.

Use after model.load_state_dict(..., strict=True), before inference:

    from sim_to_real.scp_diff_openclip4_compat import patch_openclip_text_encoder
    model = patch_openclip_text_encoder(model)
"""

from importlib.metadata import version
from types import MethodType
from typing import Any


def patch_openclip_text_encoder(model: Any) -> Any:
    """Adapt SCP-Diff's text encoder to modern batch-first OpenCLIP blocks.

    Returns the same model.  Intended for SCP-Diff's FrozenOpenCLIPEmbedder
    and OpenCLIP 4.2.2; leaves OpenCLIP 2.x unchanged.  Checkpoint weights
    and the semantics of `layer='penultimate'` remain unchanged.
    """
    openclip_version = version("open-clip-torch")
    major = int(openclip_version.split(".", 1)[0])
    if major < 4:
        return model

    encoder = model.cond_stage_model
    if encoder.__class__.__name__ != "FrozenOpenCLIPEmbedder":
        raise TypeError(
            "Expected SCP-Diff FrozenOpenCLIPEmbedder, got "
            f"{encoder.__class__.__name__}"
        )

    def encode_with_transformer(self: Any, tokens: Any) -> Any:
        # OpenCLIP 4.x transformer blocks consume [batch, seq, channels].
        x = self.model.token_embedding(tokens)
        x = x + self.model.positional_embedding.to(dtype=x.dtype)
        blocks = self.model.transformer.resblocks
        end = len(blocks) - self.layer_idx  # 1 => penultimate; 0 => last
        if end <= 0:
            raise ValueError(f"Invalid text-encoder layer_idx: {self.layer_idx}")
        mask = self.model.attn_mask
        for block in blocks[:end]:
            x = block(x, attn_mask=mask)
        return self.model.ln_final(x)

    encoder.encode_with_transformer = MethodType(encode_with_transformer, encoder)
    return model

