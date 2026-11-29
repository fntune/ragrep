"""Portable knowledge API. Use `async with KnowledgeClient(...) as client`."""
from .client import KnowledgeClient, ServiceError
from .types import (
    AskRequest, Document, EmbeddingSettings, Evidence, Feedback,
    LiveSearchSettings, ModelConnection, OperationEvent, Plugin, PublishedPage,
    PublishedRecord, RecordBatch, RecordRef, ResultPage, SearchHit,
    SearchRequest, Settings, SettingsDocument, SettingsUpdate, Source, SourceConfiguration, SourceList, SourcePolicy, SourceProgress,
    Warning, WriteReceipt,
)

__all__ = [name for name in globals() if not name.startswith("_")]
