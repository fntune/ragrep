export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type Metadata = Record<string, Json>;
export type Experience = "standard" | "enhanced" | "liveEnhanced";
export type SearchMode = "hybrid" | "semantic" | "grep" | "lexical";
export type ModelTarget = "auto" | "local" | "provider";
export interface RecordRef { sourceId: string; externalId: string }
export interface SourcePolicy { cloudContext: boolean; spotlight: boolean }
export interface SourceConfiguration {
  id: string; name: string; pluginId: string; profile: string; enabled: boolean;
  config: Metadata; credentialRef?: string | null; syncIntervalMs: number; policy: SourcePolicy;
}
export interface SourceProgress { stage: string; completed: number | null; total: number | null; unit: string; cached: number; updatedAt: string }
export interface Source extends SourceConfiguration { state: string; records: number; error?: string | null; progress?: SourceProgress | null }
export interface Plugin { id: string; name: string; configSchema: Json; supported: boolean }
export interface SourceList { sources: Source[]; plugins: Plugin[] }
export interface SearchRequest {
  query: string; sourceIds?: string[] | null; experience?: Experience; mode?: SearchMode;
  pageSize?: number; after?: string | null; before?: string | null;
}
export interface AskRequest {
  question: string; sourceIds?: string[] | null; after?: string | null; before?: string | null;
  conversationId?: string | null; target?: ModelTarget;
}
export interface Warning { code: string; message: string }
export interface SearchHit {
  id: string; record: RecordRef; title: string; snippet: string; sourceUrl?: string | null;
  metadata: Metadata; citationId: string;
  /** Elapsed search time until the first completed engine leg returned this item; absent on older services. */
  latencyMs?: number;
}
export interface ResultPage {
  operationId: string; sessionId: string; query: string; results: SearchHit[];
  nextCursor?: string | null; warnings: Warning[]; queries: string[];
  /** Full service search duration, retained on snapshot pages; absent on older services. */
  latencyMs?: number;
}
export interface Evidence {
  id: string; record: RecordRef; title: string; excerpt: string; contentRevision: string;
  passageHash: string; sourceUrl?: string | null; metadata: Metadata;
}
export interface EventData {
  started: Record<string, never>; progress: { stage: string }; results: ResultPage;
  citation: Evidence; answerDelta: { text: string }; warning: Warning;
  completed: { status: "complete" | "cancelled" | "failed"; conversationId?: string | null };
}
export type OperationEvent = { [K in keyof EventData]: {
  operationId: string; sequence: number; type: K; data: EventData[K];
} }[keyof EventData];
export interface Document { id: string; title?: string; content: string; metadata?: Metadata }
export interface RecordBatch { sourceId: string; upsert?: Document[]; delete?: string[]; idempotencyKey: string }
export interface WriteReceipt { sourceId: string; pending: boolean; publishSequence: number; readinessUrl: string }
export interface Readiness { pending?: boolean; status?: string; [key: string]: Json | undefined }
export interface Capabilities { version: number; search: boolean; ask: boolean; localEmbeddings: boolean; platform: Json }
export interface PublishedRecord { id: string; title: string; searchableText: string; metadata: Metadata; contentHash: string }
export interface PublishedPage { generationId: string | null; records: PublishedRecord[]; nextCursor?: string | null }
export interface Feedback { citationId: string; query: string; verdict: "relevant" | "irrelevant" | "helpful" | "unhelpful" }
export interface EmbeddingSettings { provider: string; modelName: string; baseUrl?: string | null; dim?: number | null; credentialRef?: string | null }
export interface ModelConnection { provider?: "openai" | "anthropic"; baseUrl: string; model: string; credentialRef?: string | null }
export interface Settings {
  localEmbedding: EmbeddingSettings; cloudEmbedding?: EmbeddingSettings | null;
  localModel: ModelConnection; providerModel?: ModelConnection | null; learning: boolean;
  liveSearch: { enabled: boolean; target: "local" | "provider"; debounceMs: number; minChars: number };
}
/** The committed settings; `revision` counts committed settings writes. */
export interface SettingsDocument extends Settings { revision: number }
/** A save with `expectedRevision` fails with `conflict` when the settings changed since that revision. */
export interface SettingsUpdate extends Settings { expectedRevision?: number }
