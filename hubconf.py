"""torch.hub entry point: ``torch.hub.load("NeuroPlato/NeuroPlato", "neuroplato", repo="<bundle>")``."""
import os
import sys

dependencies = ["torch", "numpy", "safetensors", "huggingface_hub"]

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))


def neuroplato(repo=None, device="cpu", revision=None, size=None):
    """Load NeuroPlato from a local bundle or a Hugging Face repository (see the README)."""
    from neuroplato import NeuroPlato

    return NeuroPlato.from_pretrained(repo, device=device, revision=revision, size=size)
