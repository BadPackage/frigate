// Each row pairs the default and camera editors for one task. Custom editors
// have no schema section. Keep this data independent of the React views.
function setting<G extends string | null, C extends string | null>(
  global: G,
  camera: C,
  section?: string,
) {
  return { global, camera, section };
}

export const settingsTopics = {
  cameras: [
    setting("cameraManagement", null),
    setting("systemGo2rtcStreams", null, "go2rtc_streams"),
    setting("globalFfmpeg", "cameraFfmpeg", "ffmpeg"),
    setting(null, "cameraOnvif", "onvif"),
  ],
  detection: [
    setting("globalDetect", "cameraDetect", "detect"),
    setting("globalObjects", "cameraObjects", "objects"),
    setting("globalMotion", "cameraMotion", "motion"),
    setting(null, "masksAndZones"),
    setting(null, "motionTuner"),
    setting("systemDetectorsAndModel", null, "models"),
    setting("globalAudioEvents", "cameraAudioEvents", "audio"),
  ],
  recordings: [
    setting("globalRecording", "cameraRecording", "record"),
    setting("globalSnapshots", "cameraSnapshots", "snapshots"),
    setting("globalReview", "cameraReview", "review"),
    setting("mediaSync", null),
  ],
  display: [
    setting("uiSettings", null),
    setting("globalLivePlayback", "cameraLivePlayback", "live"),
    setting("systemBirdseye", "cameraBirdseye", "birdseye"),
    setting("globalTimestampStyle", "cameraTimestampStyle", "timestamp_style"),
    setting("systemUi", null, "ui"),
  ],
  alerts: [
    setting("notifications", "cameraNotifications", "notifications"),
    setting("profiles", null),
    setting(null, "triggers"),
    setting("systemMqtt", "cameraMqttConfig", "mqtt"),
  ],
  intelligence: [
    setting("integrationSemanticSearch", null, "semantic_search"),
    setting("integrationGenerativeAi", null, "genai"),
    setting(
      "integrationFaceRecognition",
      "cameraFaceRecognition",
      "face_recognition",
    ),
    setting("integrationLpr", "cameraLpr", "lpr"),
    setting("integrationObjectClassification", null, "classification"),
    setting(
      "integrationAudioTranscription",
      "cameraAudioTranscription",
      "audio_transcription",
    ),
  ],
  access: [
    setting("users", null),
    setting("roles", null),
    setting("systemAuthentication", null, "auth"),
  ],
  network: [
    setting("systemNetworking", null, "networking"),
    setting("systemTls", null, "tls"),
    setting("systemProxy", null, "proxy"),
  ],
  maintenance: [
    setting("systemDatabase", null, "database"),
    setting("systemLogging", null, "logger"),
    setting("systemEnvironmentVariables", null, "environment_vars"),
    setting("systemTelemetry", null, "telemetry"),
    setting(null, "regionGrid"),
  ],
};

export type SettingsTopic = keyof typeof settingsTopics;
type Setting = (typeof settingsTopics)[SettingsTopic][number];
export type SettingsType = NonNullable<Setting["global" | "camera"]>;
export const topicNames = Object.keys(settingsTopics) as SettingsTopic[];

export const settingsPages = topicNames.flatMap((topic) =>
  settingsTopics[topic].flatMap((row) =>
    (["global", "camera"] as const).flatMap((level) => {
      const key = row[level];
      if (!key) return [];
      return [{ key, level, topic, row, section: row.section }];
    }),
  ),
);

export function canOpenSetting(key: SettingsType, isAdmin: boolean) {
  return isAdmin || key === "uiSettings" || key === "notifications";
}

export function settingUrl(key: SettingsType, camera?: string) {
  const params = new URLSearchParams({ page: key });
  if (camera) params.set("camera", camera);
  return "/settings?" + params.toString();
}

export function topicUrl(topic: SettingsTopic, camera?: string) {
  const params = new URLSearchParams({ topic });
  if (camera) params.set("camera", camera);
  return "/settings?" + params.toString();
}
