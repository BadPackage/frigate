import { useMemo } from "react";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import { useTranslation } from "react-i18next";
import {
  LuBell,
  LuBrain,
  LuScan,
  LuChevronRight,
  LuHardDrive,
  LuMonitor,
  LuNetwork,
  LuSearch,
  LuShield,
  LuVideo,
  LuWrench,
  LuMap,
  LuUsers,
  LuSlidersHorizontal,
} from "react-icons/lu";
import { Input } from "@/components/ui/input";
import {
  canOpenSetting,
  settingsPages,
  settingUrl,
  topicNames,
  topicUrl,
  type SettingsTopic,
  type SettingsType,
} from "@/types/settings";
import { useAllCameraOverrides } from "@/hooks/use-config-override";
import type { FrigateConfig } from "@/types/frigateConfig";
import { cn } from "@/lib/utils";

const icons = {
  cameras: LuVideo,
  detection: LuScan,
  recordings: LuHardDrive,
  display: LuMonitor,
  alerts: LuBell,
  intelligence: LuBrain,
  access: LuShield,
  network: LuNetwork,
  maintenance: LuWrench,
};

const shortcuts = [
  ["cameraManagement", LuVideo],
  ["masksAndZones", LuMap],
  ["globalRecording", LuHardDrive],
  ["users", LuUsers],
  ["uiSettings", LuSlidersHorizontal],
] as const;

// Index translated field names and YAML keys, never configuration values.
function fieldLabels(node: unknown, path = ""): string[] {
  if (!node || typeof node !== "object") return [];
  return Object.entries(node).flatMap(([key, value]) => {
    if (key === "label" && typeof value === "string") return [value, path];
    return typeof value === "object"
      ? fieldLabels(value, path ? path + "." + key : key)
      : [];
  });
}

type Props = {
  topic?: SettingsTopic;
  camera: string;
  config?: FrigateConfig;
  isAdmin: boolean;
  pending: Set<SettingsType>;
  profileName?: string | null;
};

export default function SettingsDirectory({
  topic,
  camera,
  config,
  isAdmin,
  pending,
  profileName,
}: Props) {
  const { t, i18n } = useTranslation([
    "views/settings",
    "config/global",
    "config/cameras",
  ]);
  const location = useLocation();
  const [params, setParams] = useSearchParams();
  const query = params.get("q") ?? "";
  const language = i18n.resolvedLanguage ?? "en";
  const search = query.trim().toLocaleLowerCase();
  const home = !topic && !search && isAdmin;
  const overrides = useAllCameraOverrides(
    config,
    !home && isAdmin ? camera : undefined,
  );
  const fields = useMemo(() => {
    const index = new Map<SettingsType, string[]>();
    for (const { key, section, level } of settingsPages) {
      if (!section || !canOpenSetting(key, isAdmin)) continue;
      const ns = level === "global" ? "config/global" : "config/cameras";
      const node =
        i18n.getResource(language, ns, section) ??
        i18n.getResource("en", ns, section);
      index.set(key, fieldLabels(node));
    }
    return index;
  }, [i18n, language, isAdmin]);
  const matches = settingsPages.flatMap((page) => {
    const { key, section, level, topic: group } = page;
    if (!canOpenSetting(key, isAdmin) || (!search && topic && topic !== group))
      return [];
    const label = t("menu." + key);
    const scope = t(level === "camera" ? "menu.cameras" : "menu.globalConfig");
    const title = t("directory." + group + ".title");
    const terms = [
      label,
      section,
      key,
      scope,
      t(level === "camera" ? "directory.camera" : "directory.defaults"),
      title,
      t("directory.keywords." + key, { defaultValue: "" }),
    ]
      .join(" ")
      .toLocaleLowerCase();
    const words = search.split(/\s+/).filter((word) => !terms.includes(word));
    const match = words.length
      ? fields
          .get(key)
          ?.find((field) =>
            words.every((word) => field.toLocaleLowerCase().includes(word)),
          )
      : undefined;
    if (words.length && !match) return [];
    return [{ ...page, label, match }];
  });
  const results = [...new Set(matches.map((page) => page.row))].map((row) => ({
    row,
    links: matches.filter((page) => page.row === row),
  }));
  const profile = profileName
    ? config?.cameras[camera]?.profiles?.[profileName]
    : undefined;
  return (
    <div className="mx-auto w-full max-w-6xl pb-8">
      <div className="relative my-5 md:my-7">
        <LuSearch className="pointer-events-none absolute top-1/2 left-4 size-5 -translate-y-1/2 text-muted-foreground" />
        <Input
          autoFocus={!!location.state?.focusSearch}
          type="search"
          className="h-12 rounded-xl bg-background_alt pl-12 text-base"
          aria-label={t("directory.search")}
          placeholder={t("directory.placeholder")}
          value={query}
          onChange={(event) => {
            const next = new URLSearchParams(params);
            if (event.target.value) next.set("q", event.target.value);
            else next.delete("q");
            setParams(next, { replace: true });
          }}
        />
      </div>
      {home ? (
        <>
          <h2 className="mb-3 text-sm font-medium text-muted-foreground">
            {t("directory.quick")}
          </h2>
          <div className="mb-7 flex flex-wrap gap-2">
            {shortcuts.map(([key, Icon]) => (
              <Link
                className="flex items-center gap-2 rounded-lg border border-secondary px-3 py-2 text-sm font-medium hover:bg-secondary"
                key={key}
                to={settingUrl(key, camera)}
              >
                <Icon className="size-4 text-muted-foreground" />
                {t("menu." + key)}
              </Link>
            ))}
          </div>
          <h2 className="mb-3 text-sm font-medium text-muted-foreground">
            {t("directory.browse")}
          </h2>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {topicNames.map((id) => {
              const Icon = icons[id];
              const modified = settingsPages.some(
                (page) => page.topic === id && pending.has(page.key),
              );
              return (
                <Link
                  key={id}
                  to={topicUrl(id, camera)}
                  className="group flex items-start gap-3 rounded-xl border border-secondary bg-background_alt p-4 hover:border-selected/50 md:p-5"
                >
                  <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-selected/10 text-selected">
                    <Icon className="size-5" />
                  </span>
                  <div className="flex-1">
                    <h3 className="font-semibold">
                      {t("directory." + id + ".title")}
                    </h3>
                    <p className="mt-1 text-sm leading-5 text-muted-foreground">
                      {t("directory." + id + ".summary")}
                    </p>
                    {modified && (
                      <span className="text-xs text-unsaved">
                        {t("menuDot.unsaved")}
                      </span>
                    )}
                  </div>
                  <LuChevronRight className="mt-1 size-4 shrink-0 text-muted-foreground group-hover:text-selected" />
                </Link>
              );
            })}
          </div>
        </>
      ) : (
        <>
          {search && (
            <p role="status" className="mb-4 text-sm text-muted-foreground">
              {t("directory.matches", { count: results.length })}
            </p>
          )}
          <div className="space-y-6">
            {topicNames.map((id) => {
              const pages = results.filter(
                ({ links }) => links[0].topic === id,
              );
              if (!pages.length) return null;
              const Icon = icons[id];
              return (
                <section key={id}>
                  {(!topic || search) && (
                    <h2 className="mb-2 flex items-center gap-2 font-semibold">
                      <Icon className="size-4 text-selected" />
                      {t("directory." + id + ".title")}
                    </h2>
                  )}
                  <div className="divide-y divide-secondary overflow-hidden rounded-xl border border-secondary bg-background_alt">
                    {pages.map(({ row, links }) => {
                      const { key, label, level } = links[0];
                      const match = links.find((link) => link.match)?.match;
                      const section = row.section;
                      const hasCamera = links.some(
                        (link) => link.level === "camera",
                      );
                      const fromProfile =
                        hasCamera &&
                        section &&
                        profile?.[section as keyof typeof profile];
                      const overridden =
                        hasCamera && section && overrides.includes(section);
                      const description = (
                        <div className="min-w-0 flex-1">
                          <div className="text-sm font-medium md:text-base">
                            {label}
                          </div>
                          {match && (
                            <div className="text-xs break-words text-muted-foreground">
                              {match}
                            </div>
                          )}
                          {links.some((link) => pending.has(link.key)) && (
                            <div className="text-xs text-unsaved">
                              {t("menuDot.unsaved")}
                            </div>
                          )}
                          {(fromProfile || overridden) && (
                            <div className="text-xs text-muted-foreground">
                              {fromProfile
                                ? t("menuDot.overrideProfile", {
                                    profile: profileName,
                                  })
                                : t("menuDot.overrideGlobal")}
                            </div>
                          )}
                        </div>
                      );
                      if (!isAdmin || (!row.camera && level === "global"))
                        return (
                          <Link
                            key={key}
                            to={settingUrl(key, camera)}
                            className="flex items-center gap-3 px-4 py-4 hover:bg-secondary"
                          >
                            {description}
                            <LuChevronRight className="size-4 text-muted-foreground" />
                          </Link>
                        );
                      return (
                        <div
                          key={key}
                          className="flex flex-wrap items-center gap-2 px-4 py-3"
                        >
                          {description}
                          {links.map((link) => {
                            const cameraLink = link.level === "camera";
                            const scope = t(
                              cameraLink
                                ? "directory.camera"
                                : "directory.defaults",
                            );
                            return (
                              <Link
                                key={link.key}
                                to={settingUrl(link.key, camera)}
                                aria-label={t("directory.destination", {
                                  name: label,
                                  scope,
                                })}
                                className={cn(
                                  "rounded-lg px-3 py-2 text-sm font-medium hover:ring-1 hover:ring-selected",
                                  cameraLink
                                    ? "bg-selected/10 text-selected"
                                    : "bg-secondary",
                                  pending.has(link.key) &&
                                    "ring-1 ring-unsaved",
                                )}
                              >
                                {scope}
                              </Link>
                            );
                          })}
                        </div>
                      );
                    })}
                  </div>
                </section>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}
