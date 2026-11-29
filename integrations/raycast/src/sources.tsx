import { Action, ActionPanel, Icon, List, openExtensionPreferences, showToast, Toast } from "@raycast/api";
import { useCallback, useEffect, useState } from "react";
import type { KnowledgeClient, Source } from "@ragrep/client";
import { connect, report } from "./client";
import { inline, literal } from "./markdown";

export default function Sources() {
  const [client, setClient] = useState<KnowledgeClient>();
  const [sources, setSources] = useState<Source[]>([]);
  const [loading, setLoading] = useState(true);
  const refresh = useCallback(async (connection: KnowledgeClient) => {
    setLoading(true);
    try { setSources((await connection.sources()).sources); } catch (error) { await report(error); } finally { setLoading(false); }
  }, []);
  useEffect(() => { connect().then(value => { setClient(value); return refresh(value); }).catch(async error => { setLoading(false); await report(error); }); }, [refresh]);
  const change = async (source: Source, sync: boolean) => {
    if (!client) return;
    try {
      if (sync) await client.syncSource(source.id);
      else await client.setSourceEnabled(source.id, !source.enabled);
      await showToast({ style: Toast.Style.Success, title: sync ? "Sync scheduled" : source.enabled ? "Source paused" : "Source enabled" });
      await refresh(client);
    } catch (error) { await report(error); }
  };
  return <List isLoading={loading} searchBarPlaceholder="Find a knowledge source…" isShowingDetail>
    {!sources.length && <List.EmptyView title="No Sources" description="Add sources in Ragrep, then refresh." actions={<ActionPanel>{client && <Action title="Refresh" onAction={() => refresh(client)} />}<Action title="Open Preferences" onAction={openExtensionPreferences} /></ActionPanel>} />}
    {sources.map(source => <List.Item key={source.id} title={source.name} subtitle={source.state} icon={source.enabled ? Icon.CheckCircle : Icon.Pause}
      detail={<List.Item.Detail markdown={`# ${inline(source.name)}\n\n${source.records} records · ${inline(source.profile)}\n\n${literal(source.error || source.state)}\n\nCloud context: ${source.policy.cloudContext ? "allowed" : "disabled"}\n\nSpotlight: ${source.policy.spotlight ? "enabled" : "disabled"}`} />}
      actions={<ActionPanel>
        {source.enabled && <Action title="Sync Now" icon={Icon.ArrowClockwise} onAction={() => change(source, true)} />}
        <Action title={source.enabled ? "Pause Source" : "Enable Source"} icon={source.enabled ? Icon.Pause : Icon.Play} onAction={() => change(source, false)} />
        {client && <Action title="Refresh Status" onAction={() => refresh(client)} />}
      </ActionPanel>} />)}
  </List>;
}
