import { useCallback, useMemo, useState, useEffect } from "react";
import useSWR, { mutate } from "swr";
import { useTranslation } from "react-i18next";
import axios from "axios";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import type { RJSFSchema } from "@rjsf/utils";
import type { FrigateConfig } from "@/types/frigateConfig";
import type { ConfigSectionData } from "@/types/configForm";
import type { SaveAllPreviewItem } from "@/components/overlay/detail/SaveAllPreviewPopover";
import {
  CAMERA_PAGE_BY_SECTION,
  GLOBAL_PAGE_BY_SECTION,
} from "@/components/config-form/sectionPages";
import {
  buildConfigDataForPath,
  flattenOverrides,
  parseProfileFromSectionPath,
  prepareSectionSavePayload,
} from "@/utils/configUtil";
import type { SectionStatus } from "./SingleSectionPage";
import { normalizeStreams, previewStreams, saveStreams } from "./restreams";

const parsePendingDataKey = (pendingDataKey: string) => {
  if (pendingDataKey.includes("::")) {
    const idx = pendingDataKey.indexOf("::");
    return {
      scope: "camera" as const,
      cameraName: pendingDataKey.slice(0, idx),
      sectionPath: pendingDataKey.slice(idx + 2),
    };
  }

  return {
    scope: "global" as const,
    cameraName: undefined,
    sectionPath: pendingDataKey,
  };
};

export function pendingPage(key: string) {
  const { scope, sectionPath } = parsePendingDataKey(key);
  const { actualSection } = parseProfileFromSectionPath(sectionPath);
  return (scope === "camera" ? CAMERA_PAGE_BY_SECTION : GLOBAL_PAGE_BY_SECTION)[
    actualSection
  ];
}

export function useSettingsChanges(
  config: FrigateConfig | undefined,
  profileFriendlyNames: Map<string, string>,
) {
  const { t } = useTranslation(["views/settings"]);
  // Store pending form data keyed by "sectionKey" or "cameraName::sectionKey"
  const [pendingDataBySection, setPendingDataBySection] = useState<
    Record<string, ConfigSectionData>
  >({});

  const [invalid, setInvalid] = useState<ReadonlySet<string>>(new Set());
  const [isSavingAll, setIsSavingAll] = useState(false);
  const [isAnySectionSaving, setIsAnySectionSaving] = useState(false);
  const [restartDialogOpen, setRestartDialogOpen] = useState(false);
  const pendingKeys = useMemo(
    () => Object.keys(pendingDataBySection),
    [pendingDataBySection],
  );
  const hasPendingChanges = pendingKeys.length > 0;
  const hasPendingValidationErrors = pendingKeys.some((key) =>
    invalid.has(key),
  );
  const { data: fullSchema } = useSWR<RJSFSchema>(
    hasPendingChanges ? "config/schema.json" : null,
  );
  const { data: rawPaths } = useSWR<{
    restream: { streams: Record<string, string | string[]> };
  }>("go2rtc_streams" in pendingDataBySection ? "config/raw_paths" : null);

  useEffect(() => {
    if (!config) return;
    setPendingDataBySection((prev) => {
      const kept = Object.entries(prev).filter(([key]) => {
        const { cameraName, sectionPath } = parsePendingDataKey(key);
        const { profileName } = parseProfileFromSectionPath(sectionPath);
        return (
          !cameraName ||
          (config.cameras[cameraName] &&
            (!profileName || config.profiles?.[profileName]))
        );
      });
      return kept.length === Object.keys(prev).length
        ? prev
        : Object.fromEntries(kept);
    });
  }, [config]);

  const handleSectionStatusChange = useCallback(
    (key: string, status: SectionStatus) => {
      const blocked = status.hasChanges && status.hasValidationErrors;
      setInvalid((prev) => {
        if (prev.has(key) === blocked) return prev;
        const next = new Set(prev);
        if (blocked) next.add(key);
        else next.delete(key);
        return next;
      });
    },
    [],
  );

  const handlePendingDataChange = useCallback(
    (
      sectionKey: string,
      cameraName: string | undefined,
      data: ConfigSectionData | null,
    ) => {
      const pendingDataKey = cameraName
        ? `${cameraName}::${sectionKey}`
        : sectionKey;

      setPendingDataBySection((prev) => {
        if (data === null) {
          const { [pendingDataKey]: _, ...rest } = prev;
          return rest;
        }
        return {
          ...prev,
          [pendingDataKey]: data,
        };
      });
    },
    [],
  );

  const pendingChangesPreview = useMemo<SaveAllPreviewItem[]>(() => {
    if (!config || !fullSchema) return [];

    const items: SaveAllPreviewItem[] = [];
    Object.entries(pendingDataBySection).forEach(
      ([pendingDataKey, pendingData]) => {
        if (pendingDataKey === "go2rtc_streams") {
          items.push(
            ...previewStreams(
              pendingData as Record<string, string[]>,
              normalizeStreams(rawPaths?.restream?.streams),
            ),
          );
          return;
        }
        const payload = prepareSectionSavePayload({
          pendingDataKey,
          pendingData,
          config,
          fullSchema,
        });

        if (!payload) return;

        const { scope, cameraName, sectionPath } =
          parsePendingDataKey(pendingDataKey);
        const { isProfile, profileName, actualSection } =
          parseProfileFromSectionPath(sectionPath);
        const flattened = flattenOverrides(payload.sanitizedOverrides);
        const displaySection = isProfile ? actualSection : sectionPath;

        flattened.forEach(({ path, value }) => {
          const fieldPath = path ? `${displaySection}.${path}` : displaySection;
          items.push({
            scope,
            cameraName,
            profileName: isProfile
              ? (profileFriendlyNames.get(profileName!) ?? profileName)
              : undefined,
            fieldPath,
            value,
          });
        });
      },
    );

    return items.sort((left, right) => {
      const scopeCompare = left.scope.localeCompare(right.scope);
      if (scopeCompare !== 0) return scopeCompare;
      const cameraCompare = (left.cameraName ?? "").localeCompare(
        right.cameraName ?? "",
      );
      if (cameraCompare !== 0) return cameraCompare;
      return left.fieldPath.localeCompare(right.fieldPath);
    });
  }, [
    config,
    fullSchema,
    pendingDataBySection,
    profileFriendlyNames,
    rawPaths,
  ]);

  async function handleSaveAll() {
    if (
      !config ||
      !fullSchema ||
      !hasPendingChanges ||
      hasPendingValidationErrors
    )
      return;

    setIsSavingAll(true);
    try {
      let anyNeedsRestart = false;
      const keysToClear: string[] = [];
      for (const key of pendingKeys) {
        const pendingData = pendingDataBySection[key];
        try {
          if (key === "go2rtc_streams") {
            await saveStreams(
              pendingData as Record<string, string[]>,
              Object.keys(config.restream?.streams ?? {}),
            );
          } else {
            const payload = prepareSectionSavePayload({
              pendingDataKey: key,
              pendingData,
              config,
              fullSchema,
            });

            if (!payload) {
              keysToClear.push(key);

              continue;
            }

            const configData = buildConfigDataForPath(
              payload.basePath,
              payload.sanitizedOverrides,
            );
            await axios.put("config/set", {
              requires_restart: payload.needsRestart ? 1 : 0,
              update_topic: payload.updateTopic,
              config_data: configData,
              ...(payload.replacePaths?.length
                ? { replace_paths: payload.replacePaths }
                : {}),
            });

            if (payload.needsRestart) {
              anyNeedsRestart = true;
            }
          }
          keysToClear.push(key);
        } catch {
          // Leave failed edits in the draft so the user can correct or retry them.
        }
      }
      await mutate("config");
      if (keysToClear.includes("go2rtc_streams"))
        await mutate("config/raw_paths");
      setPendingDataBySection((prev) => {
        const next = { ...prev };
        for (const key of keysToClear)
          if (next[key] === pendingDataBySection[key]) delete next[key];
        return next;
      });
      const successCount = keysToClear.length;
      const failCount = pendingKeys.length - successCount;
      const totalCount = successCount + failCount;
      if (failCount === 0) {
        if (anyNeedsRestart) {
          toast.success(
            t("toast.saveAllSuccessRestartRequired", {
              ns: "views/settings",
              count: successCount,
            }),
            {
              duration: 10000,
              action: (
                <a onClick={() => setRestartDialogOpen(true)}>
                  <Button>
                    {t("restart.button", { ns: "components/dialog" })}
                  </Button>
                </a>
              ),
            },
          );
        } else {
          toast.success(
            t("toast.saveAllSuccess", {
              ns: "views/settings",
              count: successCount,
            }),
          );
        }
      } else if (successCount > 0) {
        toast.warning(
          t("toast.saveAllPartial", {
            ns: "views/settings",
            count: totalCount,
            successCount,
            totalCount,
            failCount,
          }),
        );
      } else {
        toast.error(t("toast.saveAllFailure", { ns: "views/settings" }));
      }
    } finally {
      setIsSavingAll(false);
    }
  }
  return {
    pendingDataBySection,
    pendingKeys,
    pendingChangesPreview,
    handlePendingDataChange,
    handleSectionStatusChange,
    isSavingAll,
    setIsAnySectionSaving,
    restartDialogOpen,
    setRestartDialogOpen,
    handleSaveAll,
    undoAll: () => {
      setPendingDataBySection({});
      setInvalid(new Set());
    },
    busy: isSavingAll || isAnySectionSaving,
    saveBlocked: hasPendingValidationErrors || !fullSchema || !config,
  };
}
