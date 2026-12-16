import { LogLine, LogSeverity, LogType } from "@/types/log";

const timestampPrefix =
  /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\s+/;

const frigateLine =
  /^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})\S*\s+(DEBUG|INFO|WARN|ERROR)\s+([^\s:]+): ?(.*)$/;

const accessRequest = /^\S+ "(\S+) /;

const severities: Record<string, LogSeverity> = {
  DEBUG: "debug",
  INFO: "info",
  WARN: "warning",
  ERROR: "error",
};

function parseLine(logService: LogType, line: string): LogLine | null {
  if (line.trim().length === 0) return null;

  const match = frigateLine.exec(line);

  if (match) {
    const content = match[5].trim().replace(/\u200b/g, "\n");

    if (logService == "http" && match[4] == "frigate.http.access") {
      const request = accessRequest.exec(content);
      return {
        dateStamp: `${match[1]} ${match[2]}`,
        severity: severities[match[3]],
        section: request ? request[1] : "access",
        content: content.slice(content.indexOf('"')),
      };
    }

    return {
      dateStamp: `${match[1]} ${match[2]}`,
      severity: severities[match[3]],
      section: match[4],
      content,
    };
  }

  const timestamp = timestampPrefix.exec(line);
  const dateStamp = timestamp ? `${timestamp[1]} ${timestamp[2]}` : "";
  const rest = line.slice(timestamp?.[0].length ?? 0).trim();

  if (rest.startsWith("[LOGGING]")) {
    return {
      dateStamp,
      severity: "info",
      section: "logging",
      content: rest.slice(9).trim(),
    };
  }

  return {
    dateStamp,
    severity: "unknown" as LogSeverity,
    section: "unknown",
    content: rest.replace(/\u200b/g, "\n"),
  };
}

export function parseLogLines(logService: LogType, logs: string[]) {
  return logs
    .map((line) => parseLine(logService, line))
    .filter((value) => value != null) as LogLine[];
}
