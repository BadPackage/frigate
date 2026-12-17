import { useEffect, useMemo, useState } from "react";
import useSWR from "swr";
import { useFrigateStats } from "@/api/ws";
import { FrigateStats } from "@/types/stats";

// Matches MAX_STATS_POINTS in frigate-core.
const historyLimit = 80;

const historyKeys: Record<string, string> = {
  general:
    "detectors.inference_speed,detectors.cpu,detectors.mem,gpu_usages,processes.cpu,processes.mem,service.last_updated",
  cameras:
    "cameras.camera_fps,cameras.detection_fps,cameras.skipped_fps,cameras.ffmpeg_cpu,cameras.capture_cpu,cameras.detect_cpu,cameras.connection_quality,cameras.expected_fps,cameras.reconnects_last_hour,cameras.stalls_last_hour,camera_fps,detection_fps,skipped_fps,service.last_updated",
  enrichments: "embeddings,service.last_updated",
};

export function useSystemStats(section: string) {
  const { data: snapshot } = useSWR<FrigateStats>("stats", {
    revalidateOnFocus: false,
  });
  const keys = historyKeys[section];
  const { data: history } = useSWR<FrigateStats[]>(
    keys ? ["stats/history", { keys }] : null,
    { revalidateOnFocus: false },
  );
  const latest = useFrigateStats();
  const [live, setLive] = useState<FrigateStats[]>([]);
  useEffect(() => {
    if (!keys || !latest) return;
    setLive((previous) =>
      latest.service.last_updated > (previous.at(-1)?.service.last_updated ?? 0)
        ? [...previous.slice(1 - historyLimit), latest]
        : previous,
    );
  }, [latest, keys]);

  // Show the current sample while the selected section's history loads.
  const statsHistory = useMemo(() => {
    const samples = Array.isArray(history) ? [...history] : [];
    for (const sample of [snapshot, ...live]) {
      if (
        sample &&
        sample.service.last_updated >
          (samples.at(-1)?.service.last_updated ?? 0)
      )
        samples.push(sample);
    }
    return samples.slice(-historyLimit);
  }, [history, snapshot, live]);
  return { snapshot, statsHistory };
}
