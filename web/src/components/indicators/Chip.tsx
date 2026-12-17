import { cn } from "@/lib/utils";
import { LogSeverity } from "@/types/log";
import { ReactNode } from "react";
import { isIOS } from "react-device-detect";
import { AnimatePresence, motion } from "framer-motion";
import { useTranslation } from "react-i18next";

type ChipProps = {
  className?: string;
  children?: ReactNode | ReactNode[];
  in?: boolean;
  onClick?: () => void;
};

export default function Chip({
  className,
  children,
  in: inProp = true,
  onClick,
}: ChipProps) {
  return (
    <AnimatePresence>
      {inProp && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.5, ease: "easeInOut" }}
          className={cn(
            "flex items-center rounded-2xl px-2 py-1.5",
            className,
            !isIOS && "z-10",
          )}
          onClick={(e) => {
            e.stopPropagation();

            if (onClick) {
              onClick();
            }
          }}
        >
          {children}
        </motion.div>
      )}
    </AnimatePresence>
  );
}

type LogChipProps = {
  severity: LogSeverity;
  onClickSeverity?: () => void;
};
export function LogChip({ severity, onClickSeverity }: LogChipProps) {
  const { t } = useTranslation(["views/settings"]);
  const Tag = onClickSeverity ? "button" : "span";
  return (
    <Tag
      className={cn(
        "rounded px-1.5 py-0.5 text-xs font-medium",
        severity === "error"
          ? "bg-red-500/10 text-red-700 dark:text-red-300"
          : severity === "warning"
            ? "bg-amber-500/10 text-amber-800 dark:text-amber-300"
            : severity === "info"
              ? "bg-selected/10 text-selected"
              : "bg-secondary text-muted-foreground",
      )}
      onClick={(event) => {
        event.stopPropagation();
        onClickSeverity?.();
      }}
    >
      {t(`logger.logLevel.${severity}`)}
    </Tag>
  );
}
