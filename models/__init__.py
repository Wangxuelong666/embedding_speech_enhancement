from .ecapa_tdnn import ECAPA_TDNN, PretrainedSpeakerEncoder
from .gtcrn_half import GTCRN_Half
from .pgtcrn_half import pGTCRN_Half

MODEL_REGISTRY = {
    "GTCRN_Half": GTCRN_Half,
    "pGTCRN_Half": pGTCRN_Half,
}


def build_model(name: str = "pGTCRN_Half", **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}', available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](**kwargs)


__all__ = [
    "ECAPA_TDNN",
    "PretrainedSpeakerEncoder",
    "GTCRN_Half",
    "pGTCRN_Half",
    "build_model",
]
