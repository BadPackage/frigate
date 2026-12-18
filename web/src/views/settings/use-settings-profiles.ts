import { useMemo, useState, useEffect, useCallback } from "react";
import { useTranslation } from "react-i18next";
import useSWR, { mutate } from "swr";
import axios from "axios";
import { toast } from "sonner";
import { PROFILE_ELIGIBLE_SECTIONS } from "@/utils/configUtil";
import type { ProfileState, ProfilesApiResponse } from "@/types/profile";

import type { FrigateConfig } from "@/types/frigateConfig";

export function useSettingsProfiles(
  config: FrigateConfig | undefined,
  selectedCamera: string,
  currentSectionKey: string | undefined,
  isAdmin: boolean,
) {
  const { t } = useTranslation(["views/settings"]);
  const { data: profilesData } = useSWR<ProfilesApiResponse>(
    isAdmin && config?.profiles && Object.keys(config.profiles).length
      ? "profiles"
      : null,
  );
  const [editingProfile, setEditingProfile] = useState<
    Record<string, string | null>
  >({});

  useEffect(() => {
    if (!config) return;
    setEditingProfile((prev) => {
      const kept = Object.entries(prev).filter(
        ([camera, profile]) =>
          config.cameras[camera] && (!profile || config.profiles?.[profile]),
      );
      return kept.length === Object.keys(prev).length
        ? prev
        : Object.fromEntries(kept);
    });
  }, [config]);
  const [profilesUIEnabled, setProfilesUIEnabled] = useState(false);

  const allProfileNames = useMemo(() => {
    if (!config?.profiles) return [];
    return Object.keys(config.profiles).sort();
  }, [config]);

  const profileFriendlyNames = useMemo(() => {
    const map = new Map<string, string>();
    if (profilesData?.profiles) {
      profilesData.profiles.forEach((p) => map.set(p.name, p.friendly_name));
    }
    return map;
  }, [profilesData]);

  const handleSelectProfile = (profile: string | null) => {
    setEditingProfile((prev) => ({ ...prev, [selectedCamera]: profile }));
  };

  const handleDeleteProfileForCurrentSection = async (profile: string) => {
    const section = currentSectionKey;
    if (!selectedCamera || !section || !PROFILE_ELIGIBLE_SECTIONS.has(section))
      return;
    try {
      await axios.put("config/set", {
        requires_restart: 0,
        config_data: {
          cameras: {
            [selectedCamera]: {
              profiles: {
                [profile]: {
                  [section]: "",
                },
              },
            },
          },
        },
      });
      await mutate("config");
      handleSelectProfile(null);
      toast.success(
        t("profiles.deleteSectionSuccess", {
          ns: "views/settings",
          section: t(`configForm.sections.${section}`, {
            ns: "views/settings",
            defaultValue: section,
          }),
          profile: profileFriendlyNames.get(profile) ?? profile,
        }),
      );
    } catch {
      toast.error(t("toast.save.error.title", { ns: "common" }));
    }
  };
  const showProfileDropdown =
    !!currentSectionKey &&
    (PROFILE_ELIGIBLE_SECTIONS.has(currentSectionKey) ||
      currentSectionKey === "masksAndZones") &&
    !!selectedCamera &&
    (allProfileNames.length > 0 || profilesUIEnabled);

  const headerHasProfileData = useCallback(
    (profileName: string): boolean => {
      if (!config || !selectedCamera || !currentSectionKey) return false;
      const profileData =
        config.cameras[selectedCamera]?.profiles?.[profileName];
      if (!profileData) return false;

      if (currentSectionKey === "masksAndZones") {
        const hasZones =
          profileData.zones && Object.keys(profileData.zones).length > 0;
        const hasMotionMasks =
          profileData.motion?.mask &&
          Object.keys(profileData.motion.mask).length > 0;
        const hasObjectMasks =
          (profileData.objects?.mask &&
            Object.keys(profileData.objects.mask).length > 0) ||
          (profileData.objects?.filters &&
            Object.values(profileData.objects.filters).some(
              (f) => f.mask && Object.keys(f.mask).length > 0,
            ));
        return !!(hasZones || hasMotionMasks || hasObjectMasks);
      }

      return !!profileData[currentSectionKey as keyof typeof profileData];
    },
    [config, selectedCamera, currentSectionKey],
  );

  const selectedProfile = editingProfile[selectedCamera] ?? null;
  const profileState: ProfileState = {
    currentProfile: showProfileDropdown ? selectedProfile : null,
    allProfileNames,
    profileFriendlyNames,
  };
  return {
    profileState,
    selectedProfile,
    handleSelectProfile,
    profilesUIEnabled,
    setProfilesUIEnabled,
    showProfileDropdown,

    headerHasProfileData,
    handleDeleteProfileForCurrentSection,
    resetProfiles: () => setEditingProfile({}),
  };
}
