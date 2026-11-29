export interface SourceRecord {
  id: string;
  title: string;
  content: string;
  metadata: Record<string, string | number>;
}
export type Credentials = Record<string, string>;
export interface SyncPage {
  records: SourceRecord[];
  deletedIds: string[];
  checkpoint: unknown;
  complete: boolean;
  discoveredIds?: string[];
  progress?: { completed: number; total: number };
}
export interface Source {
  configure(config: Record<string, unknown>): unknown;
  sync(checkpoint: unknown, config: Record<string, unknown>, signal?: AbortSignal, credentials?: Credentials): Promise<SyncPage>;
}
export class Http {
  constructor(options?: { fetcher?: typeof fetch; retries?: number });
  json(url: string | URL, options?: { signal?: AbortSignal; headers?: Record<string, string>; method?: string; body?: unknown }): Promise<{ data: any; headers: Headers }>;
}
export class SnapshotSource implements Source {
  pageSize: number;
  archive: boolean;
  configure(config: Record<string, unknown>): unknown;
  discover?(signal?: AbortSignal, credentials?: Credentials): Promise<Array<{ id: string; [key: string]: unknown }>>;
  discoverPage?(cursor: unknown, signal?: AbortSignal, credentials?: Credentials): Promise<{ items: Array<{ id: string; [key: string]: unknown }>; complete: boolean; cursor: unknown }>;
  fetchRecord(item: any, signal?: AbortSignal, credentials?: Credentials): Promise<SourceRecord | null>;
  sync(checkpoint: unknown, config: Record<string, unknown>, signal?: AbortSignal, credentials?: Credentials): Promise<SyncPage>;
}
export function document(id: string, title: string, content: string, metadata?: Record<string, unknown>): SourceRecord;
export function serve(source: Source): void;
export function main(moduleURL: string, source: Source): void;
export function credential(credentials?: Credentials, name?: string): string;
export function readText(path: string, max?: number): Promise<string>;
export function hash(value: string | Uint8Array): string;
export function checkAbort(signal?: AbortSignal): void;
export function options(config: unknown, allowed: string[]): void;
export function integer(value: unknown, fallback: number, min: number, max: number, name: string): number;
export function strings(value: unknown, name: string, options?: { required?: boolean }): string[];
export function apiBase(value?: string, fallback?: string): string;
export const MAX_BYTES: number;
export const MAX_ITEMS: number;
