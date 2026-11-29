import { Action, ActionPanel, Detail, Icon, List, openExtensionPreferences, showToast, Toast, useNavigation } from "@raycast/api";
import { useEffect, useRef, useState } from "react";
import type { Evidence, KnowledgeClient, ResultPage, Source } from "@ragrep/client";
import { connect, report, sourceUrl } from "./client";
import { inert, inline, literal } from "./markdown";

function formatLatency(value: number | undefined): string | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? `${value.toFixed(1)} ms` : undefined;
}

function EvidenceView({ client, id }: { client: KnowledgeClient; id: string }) {
  const [evidence, setEvidence] = useState<Evidence>();
  useEffect(() => { const cancel = new AbortController(); client.evidence(id, { signal: cancel.signal }).then(setEvidence).catch(report); return () => cancel.abort(); }, [client, id]);
  const url = sourceUrl(evidence?.sourceUrl);
  return <Detail isLoading={!evidence} markdown={evidence ? `# ${inline(evidence.title)}\n\n${literal(evidence.excerpt)}\n\n---\n\nCitation: ${inline(evidence.id)}` : "Loading evidence…"}
    actions={<ActionPanel>{url && <Action.OpenInBrowser url={url} title="Open Source" />}{evidence && <Action.CopyToClipboard title="Copy Exact Evidence" content={evidence.excerpt} />}</ActionPanel>} />;
}

function AskView({ client, question, sourceId }: { client: KnowledgeClient; question: string; sourceId: string }) {
  const [text, setText] = useState("");
  const [citations, setCitations] = useState<Evidence[]>([]);
  const [status, setStatus] = useState("Searching your knowledge…");
  const [running, setRunning] = useState(true);
  const [warnings, setWarnings] = useState<string[]>([]);
  const cancel = useRef<AbortController | undefined>(undefined);
  useEffect(() => {
    const controller = new AbortController(); cancel.current = controller;
    void (async () => {
      try {
        for await (const event of client.ask({ question, sourceIds: sourceId ? [sourceId] : undefined }, { signal: controller.signal })) {
          if (event.type === "answerDelta") setText(value => value + event.data.text);
          if (event.type === "citation") setCitations(value => [...value, event.data]);
          if (event.type === "progress") setStatus(event.data.stage);
          if (event.type === "warning") setWarnings(value => [...value, event.data.message]);
          if (event.type === "completed") setStatus(event.data.status);
        }
      } catch (error) { if (!controller.signal.aborted) { setStatus("Unable to finish this answer"); await report(error); } }
      finally { if (!controller.signal.aborted) setRunning(false); }
    })();
    return () => controller.abort();
  }, [client, question, sourceId]);
  return <Detail isLoading={running} markdown={`# ${inline(question)}\n\n${text ? inert(text) : inline(status)}${warnings.map(warning => `\n\n> ${inline(warning)}`).join("")}`}
    actions={<ActionPanel>
      {running && <Action title="Cancel Answer" icon={Icon.Stop} onAction={() => { cancel.current?.abort(); setRunning(false); setStatus("Cancelled"); }} />}
      {text && <Action.CopyToClipboard title="Copy Answer" content={text} />}
      {citations.map((citation, i) => <Action.Push key={citation.id} title={`Evidence ${i + 1}: ${citation.title}`} target={<EvidenceView client={client} id={citation.id} />} />)}
    </ActionPanel>} />;
}

export default function Search() {
  const [client, setClient] = useState<KnowledgeClient>();
  const [sources, setSources] = useState<Source[]>([]);
  const [query, setQuery] = useState("");
  const [sourceId, setSourceId] = useState("");
  const [page, setPage] = useState<ResultPage>();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>();
  const [experience, setExperience] = useState<"standard" | "enhanced">("standard");
  const version = useRef(0);
  const { push } = useNavigation();
  useEffect(() => { let alive = true; connect().then(async value => { const list = await value.sources(); if (alive) { setClient(value); setSources(list.sources); } }).catch(value => { if (alive) setError(value.message); }); return () => { alive = false; }; }, []);
  useEffect(() => {
    const generation = ++version.current;
    const controller = new AbortController();
    setPage(undefined); setLoading(false);
    if (!client || !query.trim()) return () => controller.abort();
    const timer = setTimeout(() => {
      setLoading(true);
      client.search({ query, sourceIds: sourceId ? [sourceId] : undefined, experience, pageSize: 20 }, { signal: controller.signal })
        .then(result => { if (generation === version.current) setPage(result); }).catch(report)
        .finally(() => { if (generation === version.current) setLoading(false); });
    }, 350);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [client, query, sourceId, experience]);
  const more = async () => {
    if (!client || !page?.nextCursor || loading) return;
    const generation = version.current;
    setLoading(true);
    try { const next = await client.page(page.nextCursor); if (generation === version.current) setPage(previous => previous ? { ...next, results: [...previous.results, ...next.results] } : next); }
    catch (value) { await report(value); }
    finally { if (generation === version.current) setLoading(false); }
  };
  const common = client && query.trim() ? <>
    <Action title="Ask This Question" icon={Icon.Message} onAction={() => push(<AskView client={client} question={query} sourceId={sourceId} />)} />
    <Action title={experience === "standard" ? "Expand Search Query" : "Use Standard Search"} icon={Icon.MagnifyingGlass} onAction={() => setExperience(value => value === "standard" ? "enhanced" : "standard")} />
  </> : null;
  const searchLatency = formatLatency(page?.latencyMs);
  return <List isLoading={loading} searchText={query} onSearchTextChange={value => { setQuery(value); setExperience("standard"); }} filtering={false} isShowingDetail={!!page?.results.length}
    searchBarPlaceholder="Search your knowledge, then choose Ask for an answer…"
    searchBarAccessory={<List.Dropdown tooltip="Source scope" value={sourceId} onChange={setSourceId}><List.Dropdown.Item title="All Enabled Sources" value="" />{sources.filter(source => source.enabled).map(source => <List.Dropdown.Item key={source.id} title={source.name} value={source.id} />)}</List.Dropdown>}
    pagination={{ hasMore: !!page?.nextCursor, pageSize: 20, onLoadMore: more }}>
    {!page?.results.length && <List.EmptyView title={error ? "Connect to Ragrep" : query.trim() ? "No results" : "Search Your Knowledge"} description={error || (searchLatency ? `Search latency: ${searchLatency}. Ask is available from Actions.` : "Choose sources and type a query. Ask is available from Actions.")} actions={<ActionPanel>{common}<Action title="Open Preferences" onAction={openExtensionPreferences} /></ActionPanel>} />}
    <List.Section title="Results" subtitle={searchLatency ? `Search latency: ${searchLatency}` : undefined}>
    {page?.results.map(hit => <List.Item key={hit.id} title={hit.title || "Untitled"} subtitle={hit.record.sourceId}
      accessories={formatLatency(hit.latencyMs) ? [{ text: formatLatency(hit.latencyMs), tooltip: "Time from search start until this item was retrieved" }] : []}
      detail={<List.Item.Detail markdown={`${literal(hit.snippet)}\n\n${page.warnings.map(warning => `> ${inline(warning.message)}`).join("\n\n")}`} />}
      actions={<ActionPanel>
        {client && <Action.Push title="Inspect Evidence" target={<EvidenceView client={client} id={hit.citationId} />} />}
        {sourceUrl(hit.sourceUrl) && <Action.OpenInBrowser title="Open Source" url={sourceUrl(hit.sourceUrl)!} />}
        {common}
        <Action.CopyToClipboard title="Copy Citation ID" content={hit.citationId} />
        <Action title="Mark Relevant" icon={Icon.ThumbsUp} onAction={() => client?.feedback({ citationId: hit.citationId, query: page.query, verdict: "relevant" }).then(() => showToast({ style: Toast.Style.Success, title: "Feedback recorded" })).catch(report)} />
        <Action title="Mark Irrelevant" icon={Icon.ThumbsDown} onAction={() => client?.feedback({ citationId: hit.citationId, query: page.query, verdict: "irrelevant" }).then(() => showToast({ style: Toast.Style.Success, title: "Feedback recorded" })).catch(report)} />
      </ActionPanel>} />)}
    </List.Section>
  </List>;
}
