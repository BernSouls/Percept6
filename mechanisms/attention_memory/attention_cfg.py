"""Runner attention-object construction (extracted from runner).

Stage-2 Step 2: verbatim move of ``Stage1Runner._get_attn``;
``runner._get_attn`` now delegates here.  Zero behaviour change.
"""
from mechanisms.attention_memory.memory_attention import AttentionConfig, MemoryAttention


def get_attn(runner):
    #: [Build Z6] lazily-created MemoryAttention (keyframe bank
    #: + multi-cue verdicts). [Part 4] Z5 bundle sole path: the
    #: attention object always exists (the disabled-Z5 None
    #: return and every ``enable_z5_fixes`` gate are deleted).
    attn = getattr(runner, "_attn", None)
    if attn is None:
        # [Build Z7b] borderline abstain band 0.04 around
        # tau_relax_median (library default stays 0.0 = disabled,
        # preserving the Z6 unit-test contract; the live runner
        # opts in).  Abstention never relaxes/vetoes on its own:
        # absence of evidence keeps the legacy coast.
        # [Build Z7f] freeze_min_info 1.8: the runner also opts
        # in to the bottom-up information-content floor for
        # slot-0 freezing (library default 0.0 = disabled),
        # with the audit's 3-frame coherent-prototype warm-up
        # (a single rich gated frame no longer freezes slot 0
        # permanently).  Evidence + rationale in AttentionConfig.
        attn = MemoryAttention(AttentionConfig(
            abstain_band=0.04, freeze_min_info=1.8,
            freeze_warmup_frames=3, freeze_proto_gate=15.0,
            freeze_min_enc_contrast=0.05))
        runner._attn = attn
    return attn
