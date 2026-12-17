import { Button } from "../ui/button";
import copy from "copy-to-clipboard";
import { toast } from "sonner";
import { LuCopy } from "react-icons/lu";
import { LogLine } from "@/types/log";
import { isDesktop } from "react-device-detect";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "../ui/sheet";
import {
  Drawer,
  DrawerContent,
  DrawerDescription,
  DrawerHeader,
  DrawerTitle,
} from "../ui/drawer";
import { LogChip } from "../indicators/Chip";
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { useTranslation } from "react-i18next";
import { useDocDomain } from "@/hooks/use-doc-domain";

type LogInfoDialogProps = {
  logLine?: LogLine;
  setLogLine: (log: LogLine | undefined) => void;
};
export default function LogInfoDialog({
  logLine,
  setLogLine,
}: LogInfoDialogProps) {
  const { t } = useTranslation(["views/system"]);
  const Overlay = isDesktop ? Sheet : Drawer;
  const Content = isDesktop ? SheetContent : DrawerContent;
  const Header = isDesktop ? SheetHeader : DrawerHeader;
  const Title = isDesktop ? SheetTitle : DrawerTitle;
  const Description = isDesktop ? SheetDescription : DrawerDescription;

  const helpfulLinks = useHelpfulLinks(logLine?.content);

  return (
    <Overlay
      open={logLine != undefined}
      onOpenChange={(open) => {
        if (!open) {
          setLogLine(undefined);
        }
      }}
    >
      <Content
        className={
          isDesktop ? "overflow-y-auto" : "max-h-[80dvh] overflow-y-auto p-4"
        }
      >
        <Header>
          <Title>{t("logs.details")}</Title>
          <Description className="font-mono">{logLine?.dateStamp}</Description>
        </Header>
        {logLine && (
          <div className="mt-4 flex min-w-0 flex-col gap-5">
            <div className="flex items-center gap-3">
              <LogChip severity={logLine.severity} />
              <span className="font-mono text-sm break-all">
                {logLine.section}
              </span>
            </div>
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-medium">
                  {t("logs.type.message")}
                </h3>
                <Button
                  size="sm"
                  variant="ghost"
                  className="gap-2"
                  onClick={async () => {
                    if (await copy(logLine.content))
                      toast.success(t("logs.copy.success"));
                    else toast.error(t("logs.copy.error"));
                  }}
                >
                  <LuCopy />
                  {t("logs.copyMessage")}
                </Button>
              </div>
              <pre className="rounded-lg bg-secondary/60 p-3 text-sm [overflow-wrap:anywhere] whitespace-pre-wrap select-text">
                {logLine.content}
              </pre>
            </div>
            {helpfulLinks.length > 0 && (
              <div className="flex flex-col gap-1.5">
                <div className="text-sm text-muted-foreground">
                  {t("logs.help.title")}
                </div>
                {helpfulLinks.map((tip) => (
                  <Link
                    key={tip.link}
                    to={tip.link}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    <div className="text-sm text-selected hover:underline">
                      {t(tip.text)}
                    </div>
                  </Link>
                ))}
              </div>
            )}
          </div>
        )}
      </Content>
    </Overlay>
  );
}

function useHelpfulLinks(content: string | undefined) {
  const { getLocaleDocUrl } = useDocDomain();
  return useMemo(() => {
    if (!content) {
      return [];
    }

    const links = [];
    if (/Could not clear [\d.]* currently [\d.]*/.exec(content)) {
      links.push({
        link: getLocaleDocUrl(
          "configuration/record#will-frigate-delete-old-recordings-if-my-storage-runs-out",
        ),
        text: "logs.help.cleanup",
      });
    }

    if (/Did not detect hwaccel/.exec(content)) {
      links.push({
        link: getLocaleDocUrl("configuration/hardware_acceleration_video"),
        text: "logs.help.acceleration",
      });
    }

    if (
      content.includes("No VA display found for device /dev/dri/renderD128")
    ) {
      links.push({
        link: getLocaleDocUrl("configuration/hardware_acceleration_video"),
        text: "logs.help.verify",
      });
    }

    if (content.includes("The current SHM size of")) {
      links.push({
        link: getLocaleDocUrl(
          "frigate/installation/#calculating-required-shm-size",
        ),
        text: "logs.help.shm",
      });
    }

    return links;
  }, [content, getLocaleDocUrl]);
}
