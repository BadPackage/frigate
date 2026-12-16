import { useTranslation } from "react-i18next";

/**
 * Hook to get documentation URLs based on current language
 *
 * @returns {Object} An object containing:
 *   - getLocaleDocUrl: Function to get full documentation URL for a given path
 *   - docDomain: Current documentation domain based on language
 */
export function useDocDomain() {
  const { i18n } = useTranslation();

  const DOC_DOMAINS: Record<string, string> = {
    "zh-CN": "docs.frigate-cn.video",
  };

  const docDomain = DOC_DOMAINS[i18n.language] || "docs.frigate.video";

  /**
   * Get full documentation URL for a given path
   * @param {string} path - Documentation path (e.g. "/configuration/live")
   * @returns {string} Full documentation URL
   */
  const getLocaleDocUrl = (path: string): string => {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;
    return `https://${docDomain}${normalizedPath}`;
  };

  return {
    getLocaleDocUrl,
    docDomain,
  };
}
