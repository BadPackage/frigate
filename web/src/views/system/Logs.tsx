import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Link } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { LuArrowDown, LuCopy, LuDownload, LuSearch } from "react-icons/lu";
import axios from "axios";
import copy from "copy-to-clipboard";
import { toast } from "sonner";
import { VList, type VListHandle } from "virtua";
import { Button } from "@/components/ui/button";
import LogInfoDialog from "@/components/overlay/LogInfoDialog";
import { LogChip } from "@/components/indicators/Chip";
import { LogSettingsButton } from "@/components/filter/LogSettingsButton";
import WsMessageFeed from "@/components/ws/WsMessageFeed";
import useKeyboardListener from "@/hooks/use-keyboard-listener";
import { cn } from "@/lib/utils";
import { parseLogLine } from "@/utils/logUtil";
import { LogData, LogLine, LogSeverity, LogType, logTypes } from "@/types/log";

export default function Logs({ logService }: { logService: LogType }) {
  const { t } = useTranslation(["views/system"]);
  const labels = {
    frigate: t("logs.services.frigate"),
    stream: t("logs.services.stream"),
    http: t("logs.services.http"),
    websocket: t("logs.websocket.label"),
  };
  const active = useRef<HTMLAnchorElement>(null);
  useLayoutEffect(() => {
    active.current?.scrollIntoView({
      block: "nearest",
      inline: "nearest",
      behavior: "instant",
    });
  }, [logService]);
  const [paused, setPaused] = useState(false);
  return (
    <div className="flex size-full flex-col gap-3">
      <nav
        aria-label={t("menu.systemLogs", { ns: "common" })}
        className="flex w-fit max-w-full shrink-0 gap-1 overflow-x-auto rounded-lg bg-secondary p-1 text-sm"
      >
        {logTypes.map((item) => {
          const selected = item === logService;
          return (
            <Link
              key={item}
              ref={selected ? active : undefined}
              to={"/logs#" + item}
              aria-current={selected ? "page" : undefined}
              data-state={selected ? "on" : "off"}
              aria-label={t("selectItem", { ns: "common", item })}
              className={cn(
                "rounded-md px-2 py-1.5 font-medium md:px-4",
                selected
                  ? "bg-background text-primary shadow-sm"
                  : "text-muted-foreground hover:text-primary",
              )}
            >
              {labels[item]}
            </Link>
          );
        })}
      </nav>
      {logService === "websocket" ? (
        <div className="min-h-0 flex-1 overflow-hidden rounded-xl border border-secondary bg-background_alt">
          <WsMessageFeed maxSize={2000} />
        </div>
      ) : (
        <LogViewer
          key={logService}
          service={logService}
          paused={paused}
          onPause={setPaused}
        />
      )}
    </div>
  );
}

type Entry = { id: number; text: string; line: LogLine };
type Batch = { entries: Entry[]; shift: boolean; stick: boolean };
function parseEntries(service: LogType, lines: string[], start: number) {
  return lines.flatMap((text, i) => {
    const line = parseLogLine(service, text);
    return line ? [{ text, line, id: start + i }] : [];
  });
}

function LogViewer({
  service,
  paused,
  onPause,
}: {
  service: LogType;
  paused: boolean;
  onPause: (paused: boolean) => void;
}) {
  const { t } = useTranslation(["views/system"]);
  const [query, setQuery] = useState("");
  const [severity, setSeverity] = useState<LogSeverity[]>();
  const [selectedLog, setSelectedLog] = useState<LogLine>();
  const [batch, setBatch] = useState<Batch>({
    entries: [],
    shift: false,
    stick: true,
  });
  const [status, setStatus] = useState<
    "loading" | "failed" | "ready" | "live" | "disconnected"
  >("loading");
  const [retry, setRetry] = useState(0);
  const [older, setOlder] = useState(0);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const olderRequest = useRef<AbortController | null>(null);
  const logWrapperRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<VListHandle>(null);
  const scrolledUpRef = useRef(false);
  const [follow, setFollow] = useState(true);
  const path = "logs/" + service;
  const entries = useMemo(() => {
    const search = query.trim().toLowerCase();
    if (!search && !severity) return batch.entries;
    return batch.entries.filter(
      ({ text, line }) =>
        (!severity || severity.includes(line.severity)) &&
        (!search || text.toLowerCase().includes(search)),
    );
  }, [batch.entries, query, severity]);

  const isFollowing = useCallback(() => {
    const list = listRef.current;
    return (
      !scrolledUpRef.current &&
      (!list || list.scrollSize - list.scrollOffset - list.viewportSize < 40)
    );
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    async function readLogs() {
      setLoadingOlder(false);
      setStatus("loading");
      try {
        const { data } = await axios.get<LogData>(path, {
          params: { start: -100 },
          signal,
        });
        if (signal.aborted) return;
        const start = Math.max(0, data.totalLines - data.lines.length);
        setOlder(start);
        setBatch({
          entries: parseEntries(service, data.lines, start),
          shift: false,
          stick: true,
        });
        scrolledUpRef.current = false;
        setFollow(true);
        setStatus("ready");
      } catch {
        if (!signal.aborted) setStatus("failed");
      }
    }
    void readLogs();
    return () => {
      controller.abort();
      olderRequest.current?.abort();
      olderRequest.current = null;
    };
  }, [path, service, retry]);

  const ready = status !== "loading" && status !== "failed";
  useEffect(() => {
    if (!ready || paused) return;
    const controller = new AbortController();
    const { signal } = controller;
    async function stream() {
      const response = await fetch("api/" + path + "?stream=true", { signal });
      const reader = response.body?.getReader();
      if (!response.ok || !reader) throw new Error(response.statusText);
      const decoder = new TextDecoder();
      let buffer = "";
      if (signal.aborted) return;
      setStatus("live");
      while (!signal.aborted) {
        const { done, value } = await reader.read();
        if (signal.aborted) return;
        const lines = (buffer + decoder.decode(value, { stream: !done })).split(
          "\n",
        );
        buffer = done ? "" : (lines.pop() ?? "");
        const appended = parseEntries(service, lines, 0);
        if (appended.length) {
          const stick = isFollowing();
          setBatch((previous) => {
            const start = (previous.entries.at(-1)?.id ?? -1) + 1;
            return {
              entries: [
                ...previous.entries,
                ...appended.map((entry, i) => ({ ...entry, id: start + i })),
              ],
              shift: false,
              stick,
            };
          });
        }
        if (done) break;
      }
    }
    const disconnected = () => {
      if (!signal.aborted) setStatus("disconnected");
    };
    void stream().then(disconnected, disconnected);
    return () => controller.abort();
  }, [ready, paused, path, service, isFollowing]);

  const loadOlderLines = useCallback(
    async (all = false) => {
      if (!ready || olderRequest.current || !older) return;
      const controller = new AbortController();
      olderRequest.current = controller;
      setLoadingOlder(true);
      const start = all ? 0 : Math.max(0, older - 200);
      try {
        const { data } = await axios.get<LogData>(path, {
          params: { start, end: older },
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        const previous = parseEntries(service, data.lines, start);
        setBatch((current) => ({
          entries: [...previous, ...current.entries],
          shift: true,
          stick: false,
        }));
        setOlder(start);
      } catch (error) {
        if (!controller.signal.aborted)
          toast.error(
            t("logs.toast.error.fetchingLogsFailed", {
              errorMessage: String(error),
            }),
          );
      } finally {
        if (!controller.signal.aborted) {
          olderRequest.current = null;
          setLoadingOlder(false);
        }
      }
    },
    [older, path, ready, service, t],
  );

  const syncScrollState = useCallback(() => {
    const list = listRef.current;
    if (!list) return;
    setFollow(isFollowing());
    if (list.scrollOffset < list.viewportSize && !query && !severity)
      void loadOlderLines();
  }, [isFollowing, loadOlderLines, query, severity]);

  const jumpToLatest = useCallback(() => {
    scrolledUpRef.current = false;
    setFollow(true);
    if (entries.length)
      listRef.current?.scrollToIndex(entries.length - 1, { align: "end" });
  }, [entries.length]);
  useLayoutEffect(() => {
    if (batch.stick) jumpToLatest();
  }, [batch.stick, jumpToLatest, ready]);

  async function handleDownloadLogs() {
    try {
      const { data } = await axios.get<string>(path + "?download=true");
      const element = document.createElement("a");
      element.href = URL.createObjectURL(
        new Blob([data], { type: "text/plain" }),
      );
      element.download = service + "-logs.txt";
      element.click();
      setTimeout(() => URL.revokeObjectURL(element.href), 1000);
    } catch {
      toast.error(t("logs.download.error"));
    }
  }
  useKeyboardListener(
    ["PageDown", "PageUp", "ArrowDown", "ArrowUp"],
    (key, modifiers) => {
      const list = listRef.current;
      if (!key || !modifiers.down || !list) {
        return true;
      }

      const rowHeight = list.getItemSize(list.findItemIndex(list.scrollOffset));
      if (!rowHeight) {
        return true;
      }

      const rows = key.includes("Page") ? 10 : 1;
      const direction = key.includes("Down") ? 1 : -1;
      scrolledUpRef.current = direction < 0;
      list.scrollBy(rowHeight * rows * direction);
      syncScrollState();
      return true;
    },
  );

  useEffect(() => {
    const handleCopy = (e: ClipboardEvent) => {
      if (!logWrapperRef.current) return;

      const selection = window.getSelection();
      if (!selection?.rangeCount) return;

      const range = selection.getRangeAt(0);
      const fragment = range.cloneContents();

      const extractLogData = (element: Element) => {
        const severity =
          element.querySelector(".log-severity")?.textContent?.trim() || "";
        const dateStamp =
          element.querySelector(".log-timestamp")?.textContent?.trim() || "";
        const section =
          element.querySelector(".log-section")?.textContent?.trim() || "";
        const content =
          element.querySelector(".log-content")?.textContent?.trim() || "";

        return { severity, dateStamp, section, content };
      };

      let copyData: {
        severity: string;
        dateStamp: string;
        section: string;
        content: string;
      }[] = [];

      if (fragment.querySelectorAll(".grid").length > 0) {
        // Multiple grid elements
        copyData = Array.from(fragment.querySelectorAll(".grid")).map(
          extractLogData,
        );
      } else {
        // Try to find the closest grid element or use the first child element
        const gridElement =
          fragment.querySelector(".grid") || (fragment.firstChild as Element);

        if (gridElement instanceof Element) {
          const data = extractLogData(gridElement);
          if (data.severity || data.dateStamp || data.section || data.content) {
            copyData.push(data);
          }
        }
      }

      if (copyData.length === 0) return; // No valid data to copy

      const maxWidths = {
        severity: Math.max(...copyData.map((d) => d.severity.length)),
        dateStamp: Math.max(...copyData.map((d) => d.dateStamp.length)),
        section: Math.max(...copyData.map((d) => d.section.length)),
      };

      const pad = (str: string, length: number) => str.padEnd(length, " ");

      const copyText = copyData
        .map(
          (d) =>
            `${pad(d.severity, maxWidths.severity)} | ${pad(d.dateStamp, maxWidths.dateStamp)} | ${pad(d.section, maxWidths.section)} | ${d.content}`,
        )
        .join("\n");

      e.preventDefault();
      e.clipboardData?.setData("text/plain", copyText);
    };

    const content = logWrapperRef.current;
    content?.addEventListener("copy", handleCopy);
    return () => {
      content?.removeEventListener("copy", handleCopy);
    };
  }, []);

  return (
    <>
      <LogInfoDialog logLine={selectedLog} setLogLine={setSelectedLog} />
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex h-9 min-w-28 flex-1 items-center gap-2 rounded-lg border border-input px-3 focus-within:border-selected">
          <LuSearch className="shrink-0 text-muted-foreground" />
          <input
            type="search"
            aria-label={t("logs.search")}
            placeholder={t("logs.search")}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            className="min-w-0 flex-1 bg-transparent text-base outline-none md:text-sm"
          />
        </label>
        <LogSettingsButton
          selectedLabels={severity}
          updateLabelFilter={setSeverity}
          logSettings={{ disableStreaming: paused }}
          setLogSettings={(value) => onPause(value.disableStreaming)}
        />
        <Button
          size="sm"
          variant="ghost"
          className="px-2 md:px-3"
          aria-label={t("logs.copy.label")}
          title={t("logs.copy.label")}
          disabled={!entries.length}
          onClick={async () => {
            if (await copy(entries.map((entry) => entry.text).join("\n")))
              toast.success(t("logs.copy.success"));
            else toast.error(t("logs.copy.error"));
          }}
        >
          <LuCopy />
        </Button>
        <Button
          size="sm"
          variant="ghost"
          className="px-2 md:px-3"
          aria-label={t("logs.download.label")}
          title={t("logs.download.label")}
          onClick={handleDownloadLogs}
        >
          <LuDownload />
        </Button>
      </div>
      <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl border border-secondary bg-background_alt text-xs">
        <div
          className={cn(
            rowGrid,
            "hidden bg-secondary/50 py-3 font-medium text-muted-foreground lg:grid",
          )}
        >
          {(["label", "timestamp", "tag", "message"] as const).map((key) => (
            <span key={key}>{t("logs.type." + key)}</span>
          ))}
        </div>
        <div
          ref={logWrapperRef}
          className="min-h-0 flex-1"
          onPointerDown={() => {
            scrolledUpRef.current = false;
          }}
        >
          {entries.length ? (
            <VList
              ref={listRef}
              data={entries}
              shift={batch.shift}
              onScroll={syncScrollState}
              onWheel={(event) => {
                if (event.deltaY) {
                  scrolledUpRef.current = event.deltaY < 0;
                  syncScrollState();
                }
              }}
            >
              {({ line, id }) => (
                <div
                  key={id}
                  className={cn(
                    rowGrid,
                    "cursor-pointer border-b border-secondary/70 py-2 font-mono hover:bg-muted",
                  )}
                  onClick={() => {
                    if (!window.getSelection()?.toString())
                      setSelectedLog(line);
                  }}
                >
                  <div className="log-severity">
                    <LogChip
                      severity={line.severity}
                      onClickSeverity={() => setSeverity([line.severity])}
                    />
                  </div>
                  <span className="log-timestamp whitespace-nowrap text-muted-foreground">
                    {line.dateStamp}
                  </span>
                  <span
                    className="log-section truncate text-muted-foreground"
                    title={line.section}
                  >
                    {line.section}
                  </span>
                  <button
                    type="button"
                    className="log-content col-span-full truncate text-left select-text lg:col-span-1"
                  >
                    {line.content}
                  </button>
                </div>
              )}
            </VList>
          ) : (
            <div
              role="status"
              className="grid h-full place-items-center text-sm text-muted-foreground"
            >
              {t(
                status === "loading"
                  ? "logs.loading"
                  : status === "failed"
                    ? "logs.failed"
                    : "logs.empty",
              )}
            </div>
          )}
        </div>
        {!follow && entries.length > 0 && (
          <Button
            className="absolute right-4 bottom-12 gap-2 shadow"
            size="sm"
            onClick={jumpToLatest}
          >
            <LuArrowDown />
            {t("logs.latest")}
          </Button>
        )}
        <div className="flex min-h-10 flex-wrap items-center gap-3 border-t border-secondary px-3 text-muted-foreground">
          {ready && (
            <span className="flex items-center gap-2">
              <span
                className={cn(
                  "size-2 rounded-full",
                  paused
                    ? "bg-muted-foreground"
                    : status === "live"
                      ? "bg-success"
                      : "bg-warning",
                )}
              />
              {t(paused ? "logs.paused" : "logs." + status)}
            </span>
          )}
          {(status === "failed" || (status === "disconnected" && !paused)) && (
            <button
              className="underline"
              onClick={() => setRetry((value) => value + 1)}
            >
              {t("button.retry", { ns: "common" })}
            </button>
          )}
          {severity && (
            <button
              className="rounded bg-secondary px-2 py-1"
              onClick={() => setSeverity(undefined)}
            >
              {severity
                .map((level) =>
                  t("logger.logLevel." + level, { ns: "views/settings" }),
                )
                .join(", ")}{" "}
              ×
            </button>
          )}
          <span className="ml-auto">
            {t("logs.lines", { count: entries.length })}
          </span>
          {older > 0 && (
            <button
              disabled={loadingOlder}
              className="underline"
              onClick={() => void loadOlderLines(Boolean(query || severity))}
            >
              {t(
                loadingOlder
                  ? "logs.loading"
                  : query || severity
                    ? "logs.all"
                    : "logs.older",
              )}
            </button>
          )}
        </div>
      </div>
    </>
  );
}

const rowGrid =
  "grid grid-cols-[4.25rem_8.75rem_minmax(0,1fr)] items-center gap-x-2 gap-y-1 px-2 lg:grid-cols-[5rem_10rem_minmax(8rem,20%)_1fr] lg:px-4";
