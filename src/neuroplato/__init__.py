"""NeuroPlato: a multimodal foundation model of visual brain responses. Inference code."""
from .model import NeuroPlato, pool, rank_of, retrieve
from .source import SIGNAL_TYPES, Source, euclidean_alignment

__version__ = "0.2.0"
__all__ = ["NeuroPlato", "Source", "SIGNAL_TYPES", "euclidean_alignment", "pool", "retrieve", "rank_of", "__version__"]
