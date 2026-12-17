import { settingsPages, settingUrl, type SettingsType } from "@/types/settings";

function indexSections(level: "camera" | "global") {
  const pages: Partial<Record<string, SettingsType>> = {};
  for (const page of settingsPages) {
    if (page.level === level && page.section) pages[page.section] = page.key;
  }
  return pages;
}

export const CAMERA_PAGE_BY_SECTION = indexSections("camera");
export const GLOBAL_PAGE_BY_SECTION = indexSections("global");

export function settingsLink(
  section: string,
  level: "global" | "camera",
  cameraName?: string,
): string | undefined {
  if (level === "camera") {
    const page = CAMERA_PAGE_BY_SECTION[section];
    return page && cameraName ? settingUrl(page, cameraName) : undefined;
  }
  const page = GLOBAL_PAGE_BY_SECTION[section];
  return page ? settingUrl(page) : undefined;
}
