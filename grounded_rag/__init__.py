"""grounded-rag: a local, evaluable RAG for technical documentation. Answers cite their sources or abstain."""
from .pipeline import RAGPipeline, load_config

__all__ = ["RAGPipeline", "load_config"]
__version__ = "0.1.0"
