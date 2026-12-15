import { LogLine, LogSeverity, LogType } from "@/types/log";

const timestampPrefix =
  /^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\s+/;

const frigateLine =
  /(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})\S*\s+(DEBUG|INFO|WARN|ERROR)\s+([^\s:]+): ?(.*)$/;

const rustSeverity: Record<string, LogSeverity> = {
  DEBUG: "debug",
  INFO: "info",
  WARN: "warning",
  ERROR: "error",
};

const httpMethods = /(GET)|(POST)|(PUT)|(PATCH)|(DELETE)/;

export function parseLogLines(logService: LogType, logs: string[]) {
  if (logService == "frigate" || logService == "stream") {
    return logs
      .map((line) => {
        const match = frigateLine.exec(line);

        if (!match) {
          const timestamp = timestampPrefix.exec(line);
          const dateStamp = timestamp ? `${timestamp[1]} ${timestamp[2]}` : "";
          const infoIndex = line.indexOf("[INFO]");
          const loggingIndex = line.indexOf("[LOGGING]");

          if (loggingIndex != -1) {
            return {
              dateStamp,
              severity: "info",
              section: "logging",
              content: line
                .substring(loggingIndex + 9)
                .trim()
                .replace(/\u200b/g, "\n"),
            };
          }

          if (infoIndex != -1) {
            return {
              dateStamp,
              severity: "info",
              section: "startup",
              content: line
                .substring(infoIndex + 6)
                .trim()
                .replace(/\u200b/g, "\n"),
            };
          }

          return {
            dateStamp,
            severity: "unknown",
            section: "unknown",
            content: line
              .slice(timestamp?.[0].length ?? 0)
              .trim()
              .replace(/\u200b/g, "\n"),
          };
        }

        return {
          dateStamp: `${match[1]} ${match[2]}`,
          severity: rustSeverity[match[3]],
          section: match[4],
          content: match[5].trim().replace(/\u200b/g, "\n"),
        };
      })
      .filter((value) => value != null) as LogLine[];
  } else if (logService == "http") {
    return logs
      .map((line) => {
        if (line.trim().length === 0) return null;

        // Match full timestamp including nanoseconds
        const timestampRegex = /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+/;
        const timestampMatch = timestampRegex.exec(line);
        const fullTimestamp = timestampMatch ? timestampMatch[0] : "";
        // Remove nanoseconds from the final output
        const dateStamp = fullTimestamp.split(".")[0];

        const afterStamp = line.slice(fullTimestamp.length).trim();
        const serverLine = /^(DEBUG|INFO|WARNING|ERROR) (.*)$/.exec(afterStamp);

        if (serverLine) {
          return {
            dateStamp,
            severity: serverLine[1].toLowerCase() as LogSeverity,
            section: "server",
            content: serverLine[2],
          };
        } else if (line.includes("[LOGGING]")) {
          return {
            dateStamp,
            severity: "info",
            section: "logging",
            content: line.slice(line.indexOf("[LOGGING]") + 9).trim(),
          };
        } else if (line.includes("[INFO]")) {
          return {
            dateStamp,
            severity: "info",
            section: "startup",
            content: line.slice(fullTimestamp.length).trim(),
          };
        } else if (line.includes("[error]")) {
          // Error log
          const errorMatch = line.match(/(\[error\].*?,.*request: "[^"]*")/);
          const content = errorMatch ? errorMatch[1] : line;
          return {
            dateStamp,
            severity: "error",
            section: "error",
            content,
          };
        } else if (
          line.includes("GET") ||
          line.includes("POST") ||
          line.includes("HTTP")
        ) {
          // HTTP request log
          const httpMethodMatch = httpMethods.exec(line);
          const section = httpMethodMatch ? httpMethodMatch[0] : "META";
          const contentStart = line.indexOf('"', fullTimestamp.length);
          const content =
            contentStart !== -1 ? line.slice(contentStart).trim() : line;

          return {
            dateStamp,
            severity: "info",
            section,
            content,
          };
        } else {
          // Fallback: unknown format
          return {
            dateStamp,
            severity: "unknown",
            section: "unknown",
            content: line.slice(fullTimestamp.length).trim(),
          };
        }
      })
      .filter((value) => value !== null) as LogLine[];
  }

  return [];
}
