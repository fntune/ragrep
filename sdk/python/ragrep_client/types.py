"""The v1 camelCase wire contract; unknown response fields remain available."""
from typing import Any, Literal, NotRequired, TypedDict

Json = Any


class RecordRef(TypedDict):
    sourceId: str
    externalId: str


class SourcePolicy(TypedDict):
    cloudContext: bool
    spotlight: bool


class SourceConfiguration(TypedDict):
    id: str
    name: str
    pluginId: str
    profile: str
    enabled: bool
    config: dict[str, Json]
    credentialRef: NotRequired[str | None]
    syncIntervalMs: int
    policy: SourcePolicy


class SourceProgress(TypedDict):
    stage: str
    completed: int | None
    total: int | None
    unit: str
    cached: int
    updatedAt: str


class Source(SourceConfiguration):
    state: str
    records: int
    error: NotRequired[str | None]
    progress: NotRequired[SourceProgress | None]


class Plugin(TypedDict):
    id: str
    name: str
    configSchema: Json
    supported: bool


class SourceList(TypedDict):
    sources: list[Source]
    plugins: list[Plugin]


class SearchRequest(TypedDict):
    query: str
    sourceIds: NotRequired[list[str] | None]
    experience: NotRequired[Literal["standard", "enhanced", "liveEnhanced"]]
    mode: NotRequired[Literal["hybrid", "semantic", "grep", "lexical"]]
    pageSize: NotRequired[int]
    after: NotRequired[str | None]
    before: NotRequired[str | None]


class AskRequest(TypedDict):
    question: str
    sourceIds: NotRequired[list[str] | None]
    after: NotRequired[str | None]
    before: NotRequired[str | None]
    conversationId: NotRequired[str | None]
    target: NotRequired[Literal["auto", "local", "provider"]]


class Warning(TypedDict):
    code: str
    message: str


class SearchHit(TypedDict):
    id: str
    record: RecordRef
    title: str
    snippet: str
    sourceUrl: NotRequired[str | None]
    metadata: dict[str, Json]
    citationId: str
    # Elapsed search time until this item's first completed engine leg; absent on older services.
    latencyMs: NotRequired[float]


class ResultPage(TypedDict):
    operationId: str
    sessionId: str
    query: str
    results: list[SearchHit]
    nextCursor: NotRequired[str | None]
    warnings: list[Warning]
    queries: list[str]
    # Full service search duration, retained on snapshot pages; absent on older services.
    latencyMs: NotRequired[float]


class Evidence(TypedDict):
    id: str
    record: RecordRef
    title: str
    excerpt: str
    contentRevision: str
    passageHash: str
    sourceUrl: NotRequired[str | None]
    metadata: dict[str, Json]


class OperationEvent(TypedDict):
    operationId: str
    sequence: int
    type: Literal["started", "progress", "results", "citation", "answerDelta", "warning", "completed"]
    data: dict[str, Json]


class Document(TypedDict):
    id: str
    title: NotRequired[str]
    content: str
    metadata: NotRequired[dict[str, Json]]


class RecordBatch(TypedDict):
    sourceId: str
    upsert: NotRequired[list[Document]]
    delete: NotRequired[list[str]]
    idempotencyKey: str


class WriteReceipt(TypedDict):
    sourceId: str
    pending: bool
    publishSequence: int
    readinessUrl: str


class PublishedRecord(TypedDict):
    id: str
    title: str
    searchableText: str
    metadata: dict[str, Json]
    contentHash: str


class PublishedPage(TypedDict):
    generationId: str | None
    records: list[PublishedRecord]
    nextCursor: NotRequired[str | None]


class Feedback(TypedDict):
    citationId: str
    query: str
    verdict: Literal["relevant", "irrelevant", "helpful", "unhelpful"]


class EmbeddingSettings(TypedDict):
    provider: str
    modelName: str
    baseUrl: NotRequired[str | None]
    dim: NotRequired[int | None]
    credentialRef: NotRequired[str | None]


class ModelConnection(TypedDict):
    provider: NotRequired[Literal["openai", "anthropic"]]
    baseUrl: str
    model: str
    credentialRef: NotRequired[str | None]


class LiveSearchSettings(TypedDict):
    enabled: bool
    target: Literal["local", "provider"]
    debounceMs: int
    minChars: int


class Settings(TypedDict):
    localEmbedding: EmbeddingSettings
    cloudEmbedding: NotRequired[EmbeddingSettings | None]
    localModel: ModelConnection
    providerModel: NotRequired[ModelConnection | None]
    learning: bool
    liveSearch: LiveSearchSettings


class SettingsDocument(Settings):
    """The committed settings; `revision` counts committed settings writes."""
    revision: int


class SettingsUpdate(Settings):
    """A save with `expectedRevision` fails with `conflict` when the settings changed since then."""
    expectedRevision: NotRequired[int]
