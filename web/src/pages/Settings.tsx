import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { isMobile } from "react-device-detect";
import {
  LuChevronDown,
  LuChevronRight,
  LuSearch,
  LuVideo,
} from "react-icons/lu";
import useSWR from "swr";
import { useRestart } from "@/api/ws";
import { useIsAdmin } from "@/hooks/use-is-admin";
import { CameraNameLabel } from "@/components/camera/FriendlyNameLabel";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Toaster } from "@/components/ui/sonner";
import { ZoneMaskFilterButton } from "@/components/filter/ZoneMaskFilter";
import RestartDialog from "@/components/overlay/dialog/RestartDialog";
import SaveAllPreviewPopover from "@/components/overlay/detail/SaveAllPreviewPopover";
import { ProfileSectionDropdown } from "@/components/settings/ProfileSectionDropdown";
import type { FrigateConfig } from "@/types/frigateConfig";
import type { PolygonType } from "@/types/canvas";
import {
  canOpenSetting,
  settingsPages,
  settingUrl,
  topicNames,
  topicUrl,
} from "@/types/settings";
import { isReplayCamera } from "@/utils/cameraUtil";
import { cn } from "@/lib/utils";
import SettingsDirectory from "@/views/settings/SettingsDirectory";
import {
  pendingPage,
  useSettingsChanges,
} from "@/views/settings/use-settings-changes";
import { useSettingsProfiles } from "@/views/settings/use-settings-profiles";

const SingleSectionPage = lazy(() =>
  import("@/views/settings/SingleSectionPage").then((module) => ({
    default: module.SingleSectionPage,
  })),
);
const customViews = {
  uiSettings: lazy(() => import("@/views/settings/UiSettingsView")),
  profiles: lazy(() => import("@/views/settings/ProfilesView")),
  cameraManagement: lazy(() => import("@/views/settings/CameraManagementView")),
  motionTuner: lazy(() => import("@/views/settings/MotionTunerView")),
  masksAndZones: lazy(() => import("@/views/settings/MasksAndZonesView")),
  triggers: lazy(() => import("@/views/settings/TriggerView")),
  systemGo2rtcStreams: lazy(
    () => import("@/views/settings/RestreamsSettingsView"),
  ),
  users: lazy(() => import("@/views/settings/UsersView")),
  roles: lazy(() => import("@/views/settings/RolesView")),
  mediaSync: lazy(() => import("@/views/settings/MediaSyncSettingsView")),
  regionGrid: lazy(() => import("@/views/settings/RegionGridSettingsView")),
};

export default function Settings() {
  const { t } = useTranslation(["views/settings"]);
  const isAdmin = useIsAdmin();
  const [params, setParams] = useSearchParams();
  const page = settingsPages.find(
    ({ key }) => key === params.get("page") && canOpenSetting(key, isAdmin),
  );
  const topic =
    page?.topic ??
    topicNames.find((id) => id === params.get("topic") && isAdmin);
  const cameraPage = page?.level === "camera";
  const { data: config } = useSWR<FrigateConfig>("config");
  const cameras = useMemo(
    () =>
      Object.values(config?.cameras ?? {})
        .filter((cam) => cam.enabled_in_config && !isReplayCamera(cam.name))
        .sort((a, b) => a.ui.order - b.ui.order),
    [config],
  );
  const requested = cameras.find((cam) => cam.name === params.get("camera"));
  const selectedCamera =
    (requested && (requested.enabled || page?.key === "cameraReview")
      ? requested
      : (cameras.find((cam) => cam.enabled) ?? cameras[0])
    )?.name ?? "";
  const [filterZoneMask, setFilterZoneMask] = useState<PolygonType[]>();
  const currentSectionKey = cameraPage ? (page.section ?? page.key) : undefined;
  const profiles = useSettingsProfiles(
    config,
    selectedCamera,
    currentSectionKey,
    isAdmin,
  );
  const { profileState } = profiles;
  const changes = useSettingsChanges(config, profileState.profileFriendlyNames);
  const { send: sendRestart } = useRestart();
  const pending = new Set(
    changes.pendingKeys.map(pendingPage).filter((key) => key !== undefined),
  );
  const currentPath = profileState.currentProfile
    ? `profiles.${profileState.currentProfile}.${page?.section}`
    : page?.section;
  const currentKey = cameraPage
    ? `${selectedCamera}::${currentPath}`
    : currentPath;
  const showSaveAll = changes.pendingKeys.some((key) => key !== currentKey);
  const Custom =
    page && page.key in customViews
      ? customViews[page.key as keyof typeof customViews]
      : undefined;
  const counterpart = isAdmin && page?.row[cameraPage ? "global" : "camera"];
  const cameraParam = params.get("camera") ? selectedCamera : undefined;
  const home = cameraParam
    ? "/settings?" + new URLSearchParams({ camera: cameraParam })
    : "/settings";
  const title = t("menu.settings", { ns: "common" });
  useEffect(() => {
    document.title = page
      ? t("menu." + page.key) + " · " + t("documentTitle.default")
      : t("documentTitle.default");
  }, [page, t]);

  const editorProps = {
    selectedCamera,
    selectedZoneMask: filterZoneMask,
    onSectionStatusChange: changes.handleSectionStatusChange,
    pendingDataBySection: changes.pendingDataBySection,
    onPendingDataChange: changes.handlePendingDataChange,
    profileState,
    onDeleteProfileSection: profiles.handleDeleteProfileForCurrentSection,
    profilesUIEnabled: profiles.profilesUIEnabled,
    setProfilesUIEnabled: profiles.setProfilesUIEnabled,
    isSavingAll: changes.isSavingAll,
    onSectionSavingChange: changes.setIsAnySectionSaving,
  };

  return (
    <div className="flex size-full flex-col">
      <Toaster position="top-center" closeButton />
      <header
        className={cn(
          "flex shrink-0 flex-wrap items-center justify-between gap-2 px-4 py-3 md:px-6",
          page
            ? "border-b border-secondary"
            : "mx-auto w-full max-w-[1200px] pt-6",
        )}
      >
        <nav className="flex min-w-0 items-center gap-2" aria-label={title}>
          {!topic ? (
            <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
          ) : (
            <>
              <Link
                className="text-sm font-medium text-muted-foreground hover:text-primary"
                to={home}
              >
                {title}
              </Link>
              <LuChevronRight className="size-4 text-muted-foreground" />
              {page ? (
                <Link
                  className="truncate font-medium hover:text-selected"
                  to={topicUrl(topic, cameraParam)}
                >
                  {t("directory." + topic + ".title")}
                </Link>
              ) : (
                <h1 className="text-lg font-semibold">
                  {t("directory." + topic + ".title")}
                </h1>
              )}
            </>
          )}
          {page && (
            <Button asChild size="xs" variant="ghost">
              <Link
                to={home}
                state={{ focusSearch: true }}
                aria-label={t("directory.search")}
              >
                <LuSearch className="size-4" />
              </Link>
            </Button>
          )}
        </nav>
        <div className="flex flex-wrap items-center gap-2">
          {counterpart && (
            <Link
              className="rounded-lg border border-secondary px-3 py-2 text-sm hover:bg-secondary"
              to={settingUrl(counterpart, selectedCamera)}
            >
              {t(
                cameraPage ? "directory.viewDefaults" : "directory.editCamera",
              )}
            </Link>
          )}
          {page?.key === "masksAndZones" && (
            <ZoneMaskFilterButton
              selectedZoneMask={filterZoneMask}
              updateZoneMaskFilter={setFilterZoneMask}
            />
          )}
          {profiles.showProfileDropdown && currentSectionKey && (
            <ProfileSectionDropdown
              allProfileNames={profileState.allProfileNames}
              profileFriendlyNames={profileState.profileFriendlyNames}
              editingProfile={profileState.currentProfile}
              hasProfileData={profiles.headerHasProfileData}
              onSelectProfile={profiles.handleSelectProfile}
              iconOnly={isMobile}
            />
          )}
          {isAdmin && (!page || cameraPage) && selectedCamera && (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  className="gap-2"
                  size="sm"
                  variant={cameraPage ? "select" : "outline"}
                  aria-label={t("directory.selectCamera")}
                >
                  <LuVideo />
                  <span className="max-w-40 truncate smart-capitalize">
                    <CameraNameLabel camera={selectedCamera} />
                  </span>
                  <LuChevronDown />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                align="end"
                className="max-h-[60dvh] overflow-y-auto"
              >
                <DropdownMenuRadioGroup
                  value={selectedCamera}
                  onValueChange={(camera) => {
                    const next = new URLSearchParams(params);
                    next.set("camera", camera);
                    setParams(next);
                  }}
                >
                  {cameras.map((cam) => (
                    <DropdownMenuRadioItem
                      key={cam.name}
                      value={cam.name}
                      disabled={!cam.enabled && page?.key !== "cameraReview"}
                      className="smart-capitalize"
                    >
                      <CameraNameLabel camera={cam} />
                    </DropdownMenuRadioItem>
                  ))}
                </DropdownMenuRadioGroup>
              </DropdownMenuContent>
            </DropdownMenu>
          )}
        </div>
      </header>
      {showSaveAll && (
        <div className="flex flex-wrap items-center justify-end gap-2 border-b border-secondary bg-background_alt px-4 py-2">
          <span className="mr-auto text-sm font-medium">
            {t("unsavedChanges")}
          </span>
          <SaveAllPreviewPopover
            items={changes.pendingChangesPreview}
            className="size-8"
            align="end"
            side="bottom"
          />
          <Button
            variant="outline"
            size="sm"
            disabled={changes.busy}
            onClick={() => {
              changes.undoAll();
              profiles.resetProfiles();
            }}
          >
            {t("button.undoAll", { ns: "common" })}
          </Button>
          <Button
            variant="select"
            size="sm"
            disabled={changes.busy || changes.saveBlocked}
            onClick={changes.handleSaveAll}
          >
            {t(changes.isSavingAll ? "button.savingAll" : "button.saveAll", {
              ns: "common",
            })}
          </Button>
        </div>
      )}
      <div
        key={page?.key ?? topic ?? "home"}
        className={cn(
          "scrollbar-container min-h-0 flex-1 overflow-y-auto px-4 md:px-6",
          page && "pt-4",
        )}
      >
        <Suspense
          fallback={
            <div role="status" className="h-28 rounded-xl bg-background_alt" />
          }
        >
          {!page ? (
            <SettingsDirectory
              topic={topic}
              camera={selectedCamera}
              config={config}
              isAdmin={isAdmin}
              pending={pending}
              profileName={profiles.selectedProfile}
            />
          ) : cameraPage && !selectedCamera ? (
            <div className="text-sm text-muted-foreground">
              {t("configForm.camera.noCameras")}
            </div>
          ) : Custom ? (
            <Custom {...editorProps} />
          ) : (
            page.section && (
              <SingleSectionPage
                {...editorProps}
                sectionKey={page.section}
                level={page.level}
                showOverrideIndicator={
                  !cameraPage || !["mqtt", "onvif"].includes(page.section)
                }
              />
            )
          )}
        </Suspense>
      </div>
      <RestartDialog
        isOpen={changes.restartDialogOpen}
        onClose={() => changes.setRestartDialogOpen(false)}
        onRestart={() => sendRestart("restart")}
      />
    </div>
  );
}
