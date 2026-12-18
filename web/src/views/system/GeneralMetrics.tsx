import { SystemGraph } from "@/components/graph/SystemGraph";

import { FrigateStats, GpuInfo } from "@/types/stats";
import { useMemo, useState } from "react";

import {
  DetectorCpuThreshold,
  DetectorMemThreshold,
  ProcessMemThreshold,
  DetectorTempThreshold,
  GPUMemThreshold,
  GPUUsageThreshold,
  InferenceThreshold,
} from "@/types/graph";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import GPUInfoDialog from "@/components/overlay/GPUInfoDialog";
import { Skeleton } from "@/components/ui/skeleton";

import { cn } from "@/lib/utils";
import { useTranslation } from "react-i18next";
import { CiCircleAlert } from "react-icons/ci";

type Series = {
  name: string;
  data: { x: number; y: string | number; detail?: string }[];
};

function MetricTitle({ title, info }: { title: string; info: string }) {
  return (
    <div className="mb-5 flex items-center justify-between gap-2">
      {title}
      <Popover>
        <PopoverTrigger asChild>
          <button aria-label={title}>
            <CiCircleAlert className="size-5" />
          </button>
        </PopoverTrigger>
        <PopoverContent className="max-w-[90vw]">{info}</PopoverContent>
      </Popover>
    </div>
  );
}

export default function GeneralMetrics({
  statsHistory,
}: {
  statsHistory: FrigateStats[];
}) {
  const { t } = useTranslation(["views/system"]);
  const [showVainfo, setShowVainfo] = useState(false);

  // The first sample can predate the first successful GPU probe.
  const gpuInfo = statsHistory.find(
    (s) => Object.keys(s.gpu_usages ?? {}).length,
  )?.gpu_usages;
  const [canGetGpuInfo, gpuType] = useMemo<[boolean, GpuInfo]>(() => {
    let vaCount = 0;
    let nvCount = 0;

    Object.values(gpuInfo ?? {}).forEach((stats) => {
      if (stats.vendor === "nvidia") {
        nvCount += 1;
      } else if (stats.vendor === "amd") {
        vaCount += 1;
      }
    });

    return [vaCount > 0 || nvCount > 0, nvCount > 0 ? "nvinfo" : "vainfo"];
  }, [gpuInfo]);

  const updateTimes = useMemo(
    () => statsHistory.map((stats) => stats.service.last_updated),
    [statsHistory],
  );

  const { runners, processes, losses } = useMemo(() => {
    const series = (name: string): Series => ({ name, data: [] });
    const runner = (name: string) => ({
      average: series(name),
      percentiles: [
        series(t("general.detector.p50")),
        series(t("general.detector.p95")),
        series(t("general.detector.p99")),
      ],
      queue: series(name),
    });
    const byRunner = new Map<string, ReturnType<typeof runner>>();
    const byProcess = new Map<string, { cpu: Series; memory: Series }>();
    const skipped = series(t("general.detector.skipped"));
    const dropped = series(t("general.detector.dropped"));

    statsHistory.forEach((snapshot, x) => {
      if (snapshot.skipped_fps != null)
        skipped.data.push({ x, y: snapshot.skipped_fps });
      if (snapshot.dropped_fps != null)
        dropped.data.push({ x, y: snapshot.dropped_fps });
      const entries = Object.entries(snapshot.detectors ?? {});
      const seen = new Set<number>();
      for (const [name, det] of entries) {
        const metrics = byRunner.get(name) ?? runner(name);
        byRunner.set(name, metrics);
        metrics.average.data.push({
          x,
          y: det.inference_speed,
          detail: det.provider ?? undefined,
        });
        const latency = det.latency;
        if (latency) {
          const values = [latency.p50_ms, latency.p95_ms, latency.p99_ms];
          metrics.percentiles.forEach((s, i) =>
            s.data.push({ x, y: values[i] }),
          );
          metrics.queue.data.push({
            x,
            y: latency.queue_p95_ms,
            detail: t("general.detector.window", { count: latency.samples }),
          });
        }

        // All runners in the same process report identical CPU and RSS.
        if (det.pid != null && seen.has(det.pid)) continue;
        if (det.pid != null) seen.add(det.pid);
        const shared =
          entries.length > 1 &&
          det.pid != null &&
          entries.every(([, d]) => d.pid === det.pid);
        const label = shared ? t("general.detector.sharedProcess") : name;
        const process = byProcess.get(label) ?? {
          cpu: series(label),
          memory: series(label),
        };
        byProcess.set(label, process);
        if (det.cpu != null) process.cpu.data.push({ x, y: det.cpu });
        if (det.mem != null)
          process.memory.data.push({
            x,
            y: det.mem,
            detail:
              det.rss_mib == null
                ? undefined
                : t("general.detector.rss", { used: det.rss_mib }),
          });
      }
    });
    return {
      runners: Array.from(byRunner.values()),
      processes: Array.from(byProcess.values()),
      losses: [skipped, dropped].filter((s) => s.data.length),
    };
  }, [statsHistory, t]);
  const timedRunners = runners.filter(({ queue }) => queue.data.length);

  const gpuSeries = useMemo(() => {
    if (!statsHistory) {
      return [];
    }

    const series: {
      [key: string]: { name: string; data: { x: number; y: string }[] };
    } = {};
    let hasValidGpu = false;

    statsHistory.forEach((stats, statsIdx) => {
      if (!stats) {
        return;
      }

      Object.entries(stats.gpu_usages || {}).forEach(([key, stats]) => {
        if (!(key in series)) {
          series[key] = { name: key, data: [] };
        }

        if (stats.gpu) {
          hasValidGpu = true;
          series[key].data.push({ x: statsIdx, y: stats.gpu.slice(0, -1) });
        }
      });
    });

    if (!hasValidGpu) {
      return [];
    }

    return Object.keys(series).length > 0 ? Object.values(series) : [];
  }, [statsHistory]);

  const gpuMemSeries = useMemo(() => {
    const series = new Map<string, Series>();
    statsHistory.forEach((snapshot, x) => {
      for (const [name, gpu] of Object.entries(snapshot.gpu_usages ?? {})) {
        // Legacy NVIDIA mem measures activity. Never plot it as allocated VRAM.
        const percent =
          gpu.vram_percent ??
          (gpu.vendor === "amd" ? parseFloat(gpu.mem) : undefined);
        if (percent == null || !Number.isFinite(percent)) continue;
        const item: Series = series.get(name) ?? { name, data: [] };
        item.data.push({
          x,
          y: percent,
          detail:
            gpu.vram_used_mib != null && gpu.vram_total_mib != null
              ? t("general.hardwareInfo.vram", {
                  used: gpu.vram_used_mib,
                  total: gpu.vram_total_mib,
                })
              : undefined,
        });
        series.set(name, item);
      }
    });
    return Array.from(series.values());
  }, [statsHistory, t]);

  const gpuEncSeries = useMemo(() => {
    if (!statsHistory) {
      return [];
    }

    const series: {
      [key: string]: { name: string; data: { x: number; y: string }[] };
    } = {};
    let hasValidGpu = false;

    statsHistory.forEach((stats, statsIdx) => {
      if (!stats) {
        return;
      }

      Object.entries(stats.gpu_usages || {}).forEach(([key, stats]) => {
        if (!(key in series)) {
          series[key] = { name: key, data: [] };
        }

        if (stats.enc) {
          hasValidGpu = true;
          series[key].data.push({ x: statsIdx, y: stats.enc.slice(0, -1) });
        }
      });
    });

    if (!hasValidGpu) {
      return [];
    }

    return Object.keys(series).length > 0 ? Object.values(series) : undefined;
  }, [statsHistory]);

  const gpuDecSeries = useMemo(() => {
    if (!statsHistory) {
      return [];
    }

    const series: {
      [key: string]: { name: string; data: { x: number; y: string }[] };
    } = {};
    let hasValidGpu = false;

    statsHistory.forEach((stats, statsIdx) => {
      if (!stats) {
        return;
      }

      Object.entries(stats.gpu_usages || {}).forEach(([key, stats]) => {
        if (!(key in series)) {
          series[key] = { name: key, data: [] };
        }

        if (stats.dec) {
          hasValidGpu = true;
          series[key].data.push({ x: statsIdx, y: stats.dec.slice(0, -1) });
        }
      });
    });

    if (!hasValidGpu) {
      return [];
    }

    return Object.keys(series).length > 0 ? Object.values(series) : undefined;
  }, [statsHistory]);

  const gpuTempSeries = useMemo(() => {
    if (!statsHistory) {
      return [];
    }

    const series: {
      [key: string]: { name: string; data: { x: number; y: number }[] };
    } = {};
    let hasValidGpu = false;

    statsHistory.forEach((stats, statsIdx) => {
      if (!stats) {
        return;
      }

      Object.entries(stats.gpu_usages || {}).forEach(([key, stats]) => {
        if (!(key in series)) {
          series[key] = { name: key, data: [] };
        }

        if (stats?.temp !== undefined) {
          hasValidGpu = true;
          series[key].data.push({ x: statsIdx, y: stats.temp });
        }
      });
    });

    if (!hasValidGpu) {
      return [];
    }

    return Object.keys(series).length > 0 ? Object.values(series) : undefined;
  }, [statsHistory]);

  // Number of cards the hardware grid renders. Which ones appear depends on
  // the vendor, so the column count follows the count rather than assuming a
  // fixed set is present.
  const hardwareCardCount = useMemo(() => {
    if (!gpuInfo) {
      return 0;
    }

    return (
      1 + // gpu usage always renders alongside gpu_usages
      (gpuMemSeries.length ? 1 : 0) +
      (gpuEncSeries?.length ? 1 : 0) +
      (gpuDecSeries?.length ? 1 : 0) +
      (gpuTempSeries?.length ? 1 : 0)
    );
  }, [gpuInfo, gpuMemSeries, gpuEncSeries, gpuDecSeries, gpuTempSeries]);

  const otherProcessCpuSeries = useMemo(() => {
    if (!statsHistory) {
      return [];
    }

    const series: {
      [key: string]: { name: string; data: { x: number; y: string }[] };
    } = {};

    statsHistory.forEach((stats, statsIdx) => {
      if (!stats) {
        return;
      }

      Object.entries(stats.processes).forEach(([key, procStats]) => {
        if (!(key in series)) {
          series[key] = {
            name: t(`general.otherProcesses.series.${key}`),
            data: [],
          };
        }

        if (procStats.cpu != undefined) {
          series[key].data.push({
            x: statsIdx,
            y: procStats.cpu,
          });
        }
      });
    });
    return Object.keys(series).length > 0 ? Object.values(series) : [];
  }, [statsHistory, t]);

  const otherProcessMemSeries = useMemo(() => {
    if (!statsHistory) {
      return [];
    }

    const series: {
      [key: string]: { name: string; data: { x: number; y: string }[] };
    } = {};

    statsHistory.forEach((stats, statsIdx) => {
      if (!stats) {
        return;
      }

      Object.entries(stats.processes).forEach(([key, procStats]) => {
        if (!(key in series)) {
          series[key] = {
            name: t(`general.otherProcesses.series.${key}`),
            data: [],
          };
        }

        if (procStats.mem) {
          series[key].data.push({
            x: statsIdx,
            y: procStats.mem,
          });
        }
      });
    });
    return Object.values(series);
  }, [statsHistory, t]);

  return (
    <>
      <GPUInfoDialog
        showGpuInfo={showVainfo}
        gpuType={gpuType}
        setShowGpuInfo={setShowVainfo}
      />

      <div className="scrollbar-container flex size-full flex-col overflow-y-auto">
        <div className="text-sm font-medium text-muted-foreground">
          {t("general.detector.title")}
        </div>
        <div className="mt-4 grid w-full grid-cols-1 gap-2 sm:grid-cols-3">
          {statsHistory.length != 0 ? (
            <div className="system-card">
              <div className="mb-5">{t("general.detector.inferenceSpeed")}</div>
              {runners.map(({ average: series }) => (
                <SystemGraph
                  key={series.name}
                  name={series.name}
                  unit="ms"
                  threshold={InferenceThreshold}
                  updateTimes={updateTimes}
                  data={[series]}
                />
              ))}
            </div>
          ) : (
            <Skeleton className="aspect-video w-full rounded-lg md:rounded-2xl" />
          )}
          {statsHistory.length != 0 ? (
            <div className="system-card">
              <MetricTitle
                title={t("general.detector.cpuUsage")}
                info={t("general.detector.cpuUsageInformation")}
              />
              {processes.map(({ cpu: series }) => (
                <SystemGraph
                  key={series.name}
                  unit="%"
                  name={series.name}
                  threshold={DetectorCpuThreshold}
                  updateTimes={updateTimes}
                  data={[series]}
                />
              ))}
            </div>
          ) : (
            <Skeleton className="aspect-video w-full" />
          )}
          {statsHistory.length != 0 ? (
            <div className="system-card">
              <MetricTitle
                title={t("general.detector.memoryUsage")}
                info={t("general.detector.memoryInfo")}
              />
              {processes.map(({ memory: series }) => (
                <SystemGraph
                  key={series.name}
                  unit="%"
                  name={series.name}
                  threshold={DetectorMemThreshold}
                  updateTimes={updateTimes}
                  data={[series]}
                />
              ))}
            </div>
          ) : (
            <Skeleton className="aspect-video w-full" />
          )}
          {timedRunners.length > 0 && (
            <>
              <div className="system-card">
                <MetricTitle
                  title={t("general.detector.percentiles")}
                  info={t("general.detector.percentileInfo")}
                />
                {timedRunners.map(({ average, percentiles }) => (
                  <div key={average.name}>
                    {runners.length > 1 && (
                      <div className="text-xs text-muted-foreground">
                        {average.name}
                      </div>
                    )}
                    <SystemGraph
                      unit="ms"
                      updateTimes={updateTimes}
                      data={percentiles}
                    />
                  </div>
                ))}
              </div>
              <div className="system-card">
                <MetricTitle
                  title={t("general.detector.queue")}
                  info={t("general.detector.queueInfo")}
                />
                {timedRunners.map(({ queue }) => (
                  <SystemGraph
                    key={queue.name}
                    unit="ms"
                    updateTimes={updateTimes}
                    data={[queue]}
                  />
                ))}
              </div>
            </>
          )}
          {losses.length > 0 && (
            <div className="system-card">
              <MetricTitle
                title={t("general.detector.loss")}
                info={t("general.detector.lossInfo")}
              />
              <SystemGraph
                unit={t("general.detector.fps")}
                updateTimes={updateTimes}
                data={losses}
              />
            </div>
          )}
        </div>

        {(statsHistory.length == 0 || gpuSeries.length > 0) && (
          <>
            <div className="mt-4 flex items-center justify-between">
              <div className="text-sm font-medium text-muted-foreground">
                {t("general.hardwareInfo.gpus")}
              </div>
              {canGetGpuInfo && (
                <Button
                  className="cursor-pointer"
                  aria-label={t("general.hardwareInfo.title")}
                  size="sm"
                  onClick={() => setShowVainfo(true)}
                >
                  {t("general.hardwareInfo.title")}
                </Button>
              )}
            </div>
            <div
              className={cn(
                "mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2",
                hardwareCardCount >= 3 && "lg:grid-cols-3",
                hardwareCardCount >= 4 && "xl:grid-cols-4",
                hardwareCardCount >= 5 && "3xl:grid-cols-5",
              )}
            >
              {gpuInfo && (
                <>
                  {statsHistory.length != 0 ? (
                    <div className="system-card">
                      <div className="mb-5">
                        {t("general.hardwareInfo.gpuUsage")}
                      </div>
                      {gpuSeries.map((series) => (
                        <SystemGraph
                          key={series.name}
                          name={series.name}
                          unit="%"
                          threshold={GPUUsageThreshold}
                          updateTimes={updateTimes}
                          data={[series]}
                        />
                      ))}
                    </div>
                  ) : (
                    <Skeleton className="aspect-video w-full" />
                  )}
                  {statsHistory.length != 0 ? (
                    <>
                      {gpuMemSeries.length > 0 && (
                        <div className="system-card">
                          <div className="mb-5">
                            {t("general.hardwareInfo.gpuMemory")}
                          </div>
                          {gpuMemSeries.map((series) => (
                            <SystemGraph
                              key={series.name}
                              unit="%"
                              name={series.name}
                              threshold={GPUMemThreshold}
                              updateTimes={updateTimes}
                              data={[series]}
                            />
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <Skeleton className="aspect-video w-full" />
                  )}
                  {statsHistory.length != 0 ? (
                    <>
                      {gpuEncSeries && gpuEncSeries?.length != 0 && (
                        <div className="system-card">
                          <div className="mb-5">
                            {t("general.hardwareInfo.gpuEncoder")}
                          </div>
                          {gpuEncSeries.map((series) => (
                            <SystemGraph
                              key={series.name}
                              unit="%"
                              name={series.name}
                              threshold={GPUMemThreshold}
                              updateTimes={updateTimes}
                              data={[series]}
                            />
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <Skeleton className="aspect-video w-full" />
                  )}
                  {statsHistory.length != 0 ? (
                    <>
                      {gpuDecSeries && gpuDecSeries?.length != 0 && (
                        <div className="system-card">
                          <div className="mb-5">
                            {t("general.hardwareInfo.gpuDecoder")}
                          </div>
                          {gpuDecSeries.map((series) => (
                            <SystemGraph
                              key={series.name}
                              unit="%"
                              name={series.name}
                              threshold={GPUMemThreshold}
                              updateTimes={updateTimes}
                              data={[series]}
                            />
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <Skeleton className="aspect-video w-full" />
                  )}
                  {statsHistory.length != 0 ? (
                    <>
                      {gpuTempSeries && gpuTempSeries?.length != 0 && (
                        <div className="system-card">
                          <div className="mb-5">
                            {t("general.hardwareInfo.gpuTemperature")}
                          </div>
                          {gpuTempSeries.map((series) => (
                            <SystemGraph
                              key={series.name}
                              name={series.name}
                              unit="°C"
                              threshold={DetectorTempThreshold}
                              updateTimes={updateTimes}
                              data={[series]}
                            />
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <Skeleton className="aspect-video w-full" />
                  )}
                </>
              )}
            </div>
          </>
        )}

        {(otherProcessCpuSeries.length > 0 ||
          otherProcessMemSeries.length > 0) && (
          <>
            <div className="mt-4 text-sm font-medium text-muted-foreground">
              {t("general.otherProcesses.title")}
            </div>
            <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2">
              <div className="system-card">
                <div className="mb-5">
                  {t("general.otherProcesses.processCpuUsage")}
                </div>
                {otherProcessCpuSeries.map((series, index) => (
                  <SystemGraph
                    key={`other-process-cpu-${index}`}
                    unit="%"
                    threshold={DetectorCpuThreshold}
                    updateTimes={updateTimes}
                    data={[series]}
                  />
                ))}
              </div>

              <div className="system-card">
                <div className="mb-5">
                  {t("general.otherProcesses.processMemoryUsage")}
                </div>
                {otherProcessMemSeries.map((series, index) => (
                  <SystemGraph
                    key={`other-process-mem-${index}`}
                    unit="%"
                    threshold={ProcessMemThreshold}
                    updateTimes={updateTimes}
                    data={[series]}
                  />
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </>
  );
}
