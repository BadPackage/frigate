import axios from "axios";
import isEqual from "lodash/isEqual";
import type { SaveAllPreviewItem } from "@/components/overlay/detail/SaveAllPreviewPopover";
import { maskCredentials } from "@/utils/credentialMask";

type Streams = Record<string, string[]>;

export function normalizeStreams(
  streams: Record<string, string | string[]> | undefined,
): Record<string, string[]> {
  if (!streams) return {};
  const result: Record<string, string[]> = {};
  for (const [name, urls] of Object.entries(streams)) {
    result[name] = Array.isArray(urls) ? urls : [urls];
  }
  return result;
}

export function previewStreams(liveStreams: Streams, serverStreams: Streams) {
  const items: SaveAllPreviewItem[] = [];

  for (const [name, urls] of Object.entries(liveStreams)) {
    if (name in serverStreams && isEqual(urls, serverStreams[name])) continue;
    const masked = urls.map((url) => maskCredentials(url));
    items.push({
      scope: "global",
      fieldPath: `restream.streams.${name}`,
      value: masked.length === 1 ? masked[0] : masked,
    });
  }

  // Deleted streams (present in saved config, absent from pending)
  for (const name of Object.keys(serverStreams)) {
    if (name in liveStreams) continue;
    items.push({
      scope: "global",
      fieldPath: `restream.streams.${name}`,
      value: "",
    });
  }

  return items;
}

export async function saveStreams(liveStreams: Streams, names: string[]) {
  const streamsPayload: Record<string, string[] | string> = {
    ...liveStreams,
  };
  const deletedStreamNames = names.filter((name) => !(name in liveStreams));
  for (const deleted of deletedStreamNames) {
    streamsPayload[deleted] = "";
  }

  await axios.put("config/set", {
    requires_restart: 0,
    config_data: { restream: { streams: streamsPayload } },
  });

  const restreamUpdates: Promise<unknown>[] = [];
  for (const [streamName, urls] of Object.entries(liveStreams)) {
    if (urls[0]) {
      restreamUpdates.push(
        axios.put(
          `restream/streams/${streamName}?src=${encodeURIComponent(urls[0])}`,
        ),
      );
    }
  }
  for (const deleted of deletedStreamNames) {
    restreamUpdates.push(axios.delete(`restream/streams/${deleted}`));
  }
  await Promise.allSettled(restreamUpdates);
}
