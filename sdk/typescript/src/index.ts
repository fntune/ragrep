import type {
  AskRequest, Capabilities, Evidence, Feedback, OperationEvent, PublishedPage, Readiness,
  RecordBatch, ResultPage, SearchRequest, SettingsDocument, SettingsUpdate,
  Source, SourceConfiguration, SourceList, WriteReceipt,
} from "./types.js";
export * from "./types.js";

export class ServiceError extends Error {
  constructor(public readonly code: string, message: string, public readonly status: number,
    public readonly retryAfterMs?: number) { super(message); this.name = "ServiceError"; }
}
export interface RequestOptions { signal?: AbortSignal }
export interface ClientOptions { baseUrl: string; token: string; fetch?: typeof fetch }

/** One bearer-authenticated service connection. Never retries mutations implicitly. */
export class KnowledgeClient {
  private readonly baseUrl: string;
  private readonly token: string;
  private readonly transport: typeof fetch;
  constructor(options: ClientOptions) {
    const url = new URL(options.baseUrl);
    if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || url.search || url.hash) {
      throw new TypeError("baseUrl must be an HTTP(S) service address without credentials, query, or fragment");
    }
    if (!options.token) throw new TypeError("A service bearer token is required");
    this.baseUrl = options.baseUrl.replace(/\/$/, "");
    this.token = options.token;
    this.transport = options.fetch ?? globalThis.fetch;
  }
  private async response(method: string, path: string, body: unknown, options: RequestOptions = {}): Promise<Response> {
    let response: Response;
    try {
      response = await this.transport(this.baseUrl + path, {
        method, redirect: "error", signal: options.signal,
        headers: { authorization: `Bearer ${this.token}`, accept: "application/json, text/event-stream",
          ...(body === undefined ? {} : { "content-type": "application/json" }) },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (error) {
      if (options.signal?.aborted || (error instanceof Error && error.name === "AbortError")) throw error;
      throw new ServiceError("serviceUnavailable", "Knowledge service unavailable", 0);
    }
    if (!response.ok) {
      const value = await response.json().catch(() => null) as { error?: { code?: string; message?: string; retryAfterMs?: number } } | null;
      throw new ServiceError(value?.error?.code ?? "serviceUnavailable", value?.error?.message ?? `Service returned HTTP ${response.status}`,
        response.status, value?.error?.retryAfterMs);
    }
    return response;
  }
  private async json<T>(method: string, path: string, body?: unknown, options: RequestOptions = {}): Promise<T> {
    const response = await this.response(method, path, body, options);
    if (response.status === 204) return undefined as T;
    try { return await response.json() as T; }
    catch { throw new ServiceError("invalidResponse", "Invalid knowledge service response", response.status); }
  }
  search(request: SearchRequest, options?: RequestOptions): Promise<ResultPage> { return this.json("POST", "/v1/search", request, options); }
  page(cursor: string, options?: RequestOptions): Promise<ResultPage> { return this.json("GET", `/v1/pages?cursor=${encodeURIComponent(cursor)}`, undefined, options); }
  evidence(id: string, options?: RequestOptions): Promise<Evidence> { return this.json("GET", `/v1/evidence/${encodeURIComponent(id)}`, undefined, options); }
  sources(options?: RequestOptions): Promise<SourceList> { return this.json("GET", "/v1/sources", undefined, options); }
  source(id: string, options?: RequestOptions): Promise<Source> { return this.json("GET", `/v1/sources/${encodeURIComponent(id)}`, undefined, options); }
  configureSource(source: SourceConfiguration, options?: RequestOptions): Promise<Source> { return this.json("PUT", `/v1/sources/${encodeURIComponent(source.id)}`, source, options); }
  /** The external ID goes as base64url, because URL parsing drops `.` and `..` path segments. */
  record(sourceId: string, externalId: string, options?: RequestOptions): Promise<ResultPage> { return this.json("GET", `/v1/records/${encodeURIComponent(sourceId)}/${base64url(externalId)}`, undefined, options); }
  setSourceEnabled(id: string, enabled: boolean, options?: RequestOptions): Promise<Source> { return this.json("PUT", `/v1/sources/${encodeURIComponent(id)}/enabled`, { enabled }, options); }
  syncSource(id: string, options?: RequestOptions): Promise<unknown> { return this.json("POST", `/v1/sources/${encodeURIComponent(id)}/sync`, {}, options); }
  removeSource(id: string, options?: RequestOptions): Promise<unknown> { return this.json("DELETE", `/v1/sources/${encodeURIComponent(id)}`, undefined, options); }
  writeRecords(batch: RecordBatch, options?: RequestOptions): Promise<WriteReceipt> { return this.json("POST", "/v1/records", batch, options); }
  readiness(id: string, options?: RequestOptions): Promise<Readiness> {
    return this.json("GET", `/v1/readiness/${encodeURIComponent(id)}`, undefined, options);
  }
  published(id: string, cursor?: string, options?: RequestOptions): Promise<PublishedPage> {
    return this.json("GET", `/v1/published/${encodeURIComponent(id)}${cursor ? `?cursor=${encodeURIComponent(cursor)}` : ""}`, undefined, options);
  }
  feedback(feedback: Feedback, options?: RequestOptions): Promise<unknown> { return this.json("POST", "/v1/feedback", feedback, options); }
  resetFeedback(options?: RequestOptions): Promise<unknown> { return this.json("DELETE", "/v1/feedback", undefined, options); }
  settings(options?: RequestOptions): Promise<SettingsDocument> { return this.json("GET", "/v1/settings", undefined, options); }
  capabilities(options?: RequestOptions): Promise<Capabilities> { return this.json("GET", "/v1/capabilities", undefined, options); }
  configureSettings(settings: SettingsUpdate, options?: RequestOptions): Promise<SettingsDocument> { return this.json("PUT", "/v1/settings", settings, options); }
  cancel(id: string, options?: RequestOptions): Promise<unknown> { return this.json("POST", `/v1/operations/${encodeURIComponent(id)}/cancel`, {}, options); }

  /** Breaking iteration or aborting its signal cancels the known server operation. */
  async *ask(request: AskRequest, options: RequestOptions = {}): AsyncGenerator<OperationEvent> {
    const response = await this.response("POST", "/v1/ask", request, options);
    if (!response.headers.get("content-type")?.includes("text/event-stream") || !response.body) {
      throw new ServiceError("invalidResponse", "Expected an Ask event stream", response.status);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", operationId: string | undefined, completed = false;
    try {
      while (true) {
        const { value, done } = await reader.read();
        buffer += decoder.decode(value, { stream: !done });
        if (buffer.length > 2_000_000) throw new ServiceError("invalidResponse", "Ask event exceeds size limit", 200);
        let match: RegExpExecArray | null;
        while ((match = /\r?\n\r?\n/.exec(buffer))) {
          const frame = buffer.slice(0, match.index);
          buffer = buffer.slice(match.index + match[0].length);
          const data = frame.split(/\r?\n/).filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).replace(/^ /, "")).join("\n");
          if (!data) continue;
          let event: OperationEvent;
          try { event = JSON.parse(data) as OperationEvent; }
          catch { throw new ServiceError("invalidResponse", "Malformed Ask event", 200); }
          if (typeof event.operationId !== "string" || typeof event.sequence !== "number" || typeof event.type !== "string") {
            throw new ServiceError("invalidResponse", "Malformed Ask event", 200);
          }
          operationId = event.operationId;
          completed = event.type === "completed";
          yield event;
          if (completed) return;
        }
        if (done) {
          throw new ServiceError("streamInterrupted", "Ask stream ended before completion", 200);
        }
      }
    } catch (error) {
      if (error instanceof ServiceError || options.signal?.aborted || (error instanceof Error && error.name === "AbortError")) throw error;
      throw new ServiceError("streamInterrupted", "Ask stream interrupted", 200);
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
      if (operationId && !completed) await this.cancel(operationId).catch(() => {});
    }
  }
}

function base64url(text: string): string {
  let binary = "";
  for (const byte of new TextEncoder().encode(text)) binary += String.fromCharCode(byte);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}
