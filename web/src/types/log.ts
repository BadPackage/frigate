export type LogData = {
  totalLines: number;
  lines: string[];
};

export type LogSeverity = "info" | "warning" | "error" | "debug" | "unknown";

export type LogLine = {
  dateStamp: string;
  severity: LogSeverity;
  section: string;
  content: string;
};

export const logTypes = ["frigate", "stream", "http", "websocket"] as const;
export type LogType = (typeof logTypes)[number];

export type LogSettingsType = {
  disableStreaming: boolean;
};
