import { useContext, useMemo } from "react";
import { AuthContext } from "@/context/auth-context";
import useSWR from "swr";
import { FrigateConfig } from "@/types/frigateConfig";
import { isReplayCamera } from "@/utils/cameraUtil";

export function useAllowedCameras() {
  const { auth } = useContext(AuthContext);
  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });

  const seesAll =
    auth.user?.role === "viewer" ||
    auth.user?.role === "admin" ||
    !auth.isAuthenticated; // anonymous internal port

  // the same array until the cameras change: callers derive memoized lists
  // and effect dependencies from it, and a new array every render made
  // those effects run, set state and render again without end
  return useMemo(() => {
    if (seesAll) {
      // all cameras, excluding replay cameras
      return config?.cameras
        ? Object.keys(config.cameras).filter((name) => !isReplayCamera(name))
        : [];
    }

    return (auth.allowedCameras || []).filter((name) => !isReplayCamera(name));
  }, [seesAll, config?.cameras, auth.allowedCameras]);
}
