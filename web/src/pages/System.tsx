import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { isDesktop } from "react-device-detect";
import {
  LuActivity,
  LuHardDrive,
  LuHeartPulse,
  LuSearchCode,
  LuScrollText,
  LuVideo,
} from "react-icons/lu";
import useSWR from "swr";
import TimeAgo from "@/components/dynamic/TimeAgo";
import NoticeFilterButton from "@/components/health/NoticeFilterButton";
import { Toaster } from "@/components/ui/sonner";
import { FrigateConfig } from "@/types/frigateConfig";
import { DEFAULT_NOTICE_FILTER } from "@/types/health";
import { logTypes } from "@/types/log";
import { cn } from "@/lib/utils";
import { useSystemStats } from "@/views/system/use-system-stats";

const Health = lazy(() => import("@/views/system/HealthMetrics"));
const General = lazy(() => import("@/views/system/GeneralMetrics"));
const Cameras = lazy(() => import("@/views/system/CameraMetrics"));
const Enrichments = lazy(() => import("@/views/system/EnrichmentMetrics"));
const Storage = lazy(() => import("@/views/system/StorageMetrics"));
const Logs = lazy(() => import("@/views/system/Logs"));

const sections = [
  ["health", LuHeartPulse],
  ["general", LuActivity],
  ["cameras", LuVideo],
  ["storage", LuHardDrive],
  ["enrichments", LuSearchCode],
  ["logs", LuScrollText],
] as const;

export default function System() {
  const { t } = useTranslation(["views/system"]);
  const { pathname, hash } = useLocation();
  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });
  const [noticeFilter, setNoticeFilter] = useState(DEFAULT_NOTICE_FILTER);
  const active = useRef<HTMLAnchorElement>(null);
  const visible = sections.filter(
    ([id]) =>
      id !== "enrichments" ||
      (!config && hash === "#enrichments") ||
      config?.semantic_search.enabled ||
      config?.lpr.enabled ||
      config?.face_recognition.enabled,
  );
  const section =
    pathname.replace(/\/$/, "") === "/logs"
      ? "logs"
      : (visible.find(([id]) => hash === "#" + id)?.[0] ?? "health");
  const service = logTypes.find((id) => hash === "#" + id) ?? "frigate";
  const { snapshot, statsHistory } = useSystemStats(section);
  const lastUpdated =
    section === "storage"
      ? snapshot?.service.last_updated
      : statsHistory.at(-1)?.service.last_updated;

  useEffect(() => {
    document.title = t(
      section === "logs"
        ? "documentTitle.logs." + service
        : "documentTitle." + section,
    );
    active.current?.scrollIntoView({
      block: "nearest",
      inline: "nearest",
      behavior: "instant",
    });
  }, [section, service, t, visible.length]);

  return (
    <div className="mx-auto flex size-full max-w-[1800px] flex-col gap-3 px-3 py-2 md:gap-5 md:px-6 md:py-4">
      <Toaster position="top-center" closeButton />
      <header className="flex min-h-9 shrink-0 items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-3">
          <h1 className="text-xl font-semibold tracking-tight md:text-2xl">
            {t("title")}
          </h1>
          {snapshot && (
            <span className="truncate rounded-md bg-secondary px-2 py-1 font-mono text-xs text-muted-foreground">
              {snapshot.service.version}
            </span>
          )}
        </div>
        {section === "health" ? (
          <NoticeFilterButton
            filter={noticeFilter}
            onFilterChange={setNoticeFilter}
          />
        ) : (
          section !== "logs" &&
          !!lastUpdated && (
            <div className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
              {isDesktop && t("lastRefreshed")}{" "}
              <TimeAgo time={lastUpdated * 1000} dense />
            </div>
          )
        )}
      </header>
      <nav
        aria-label={t("title")}
        className="flex shrink-0 [scrollbar-width:none] gap-1 overflow-x-auto border-b border-secondary md:gap-6"
      >
        {visible.map(([id, Icon]) => {
          const selected = id === section;
          const label =
            id === "logs"
              ? t("menu.systemLogs", { ns: "common" })
              : t(id + ".title");
          return (
            <Link
              key={id}
              ref={selected ? active : undefined}
              to={
                id === "logs"
                  ? selected
                    ? pathname + hash
                    : "/logs"
                  : "/system#" + id
              }
              aria-current={selected ? "page" : undefined}
              data-state={selected ? "on" : "off"}
              aria-label={t("selectItem", { ns: "common", item: label })}
              className={cn(
                "flex shrink-0 grow flex-col items-center gap-1 border-b-2 px-0.5 pt-1 pb-2 text-[11px] font-medium sm:grow-0 sm:flex-row sm:gap-2 sm:px-1 sm:pb-3 sm:text-sm",
                selected
                  ? "border-selected text-primary"
                  : "border-transparent text-muted-foreground hover:text-primary",
              )}
            >
              <Icon className={cn("size-4", selected && "text-selected")} />
              {label}
            </Link>
          );
        })}
      </nav>
      <main className="min-h-0 flex-1">
        <Suspense
          fallback={
            <div role="status" className="h-36 rounded-xl bg-background_alt" />
          }
        >
          {section === "health" && <Health noticeFilter={noticeFilter} />}
          {section === "general" && <General statsHistory={statsHistory} />}
          {section === "enrichments" && (
            <Enrichments statsHistory={statsHistory} />
          )}
          {section === "cameras" && <Cameras statsHistory={statsHistory} />}
          {section === "storage" && <Storage />}
          {section === "logs" && <Logs logService={service} />}
        </Suspense>
      </main>
    </div>
  );
}
