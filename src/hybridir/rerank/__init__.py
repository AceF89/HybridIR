"""Cross-encoder reranking: reorder fused candidates by a joint query-document model."""
from .cross_encoder import CrossEncoderReranker

__all__ = ["CrossEncoderReranker"]
