import { useState } from "react";
import useSWR from "swr";
import { useTranslation } from "react-i18next";
import { useDateLocale } from "@/hooks/use-date-locale";
import { useTimeFormat } from "@/hooks/use-date-utils";
import { FrigateConfig } from "@/types/frigateConfig";
import { Threshold } from "@/types/graph";
import { formatUnixTimestampToDateTime } from "@/utils/dateUtil";

type SystemGraphProps = {
  name?: string;
  unit: string;
  threshold?: Threshold;
  dataLabels?: string[];
  updateTimes: number[];
  data: {
    name: string;
    data: { x: number; y: string | number; detail?: string }[];
  }[];
};

const colors = ["var(--color-selected)", "#a855f7", "#e59521"];

export function SystemGraph({
  name,
  unit,
  threshold,
  dataLabels,
  updateTimes,
  data,
}: SystemGraphProps) {
  const { t } = useTranslation(["views/system", "common"]);
  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });
  const locale = useDateLocale();
  const timeFormat = useTimeFormat(config);
  const [cursor, setCursor] = useState<number>();
  const count = updateTimes.length;
  const index = Math.min(cursor ?? count - 1, count - 1);
  const time = (i: number) =>
    updateTimes[i]
      ? formatUnixTimestampToDateTime(updateTimes[i], {
          timezone: config?.ui.timezone,
          locale,
          date_format: t(`time.formattedTimestampHourMinute.${timeFormat}`, {
            ns: "common",
          }),
        })
      : "";
  const series = data.map(({ name: label, data: points }, i) => ({
    label: dataLabels ? t("cameras.label." + dataLabels[i]) : (name ?? label),
    points: points
      .map(({ x, y, detail }) => ({ x, y: Number(y), detail }))
      .filter((p) => Number.isFinite(p.y)),
  }));
  const max = Math.max(
    1,
    unit === "%" && threshold ? threshold.warning : 0,
    ...series.flatMap((s) => s.points.map((p) => p.y)),
  );
  const x = (i: number) => ((i + 0.5) * 100) / count;
  const y = (value: number) => 98 - (96 * value) / max;
  const color = (value: number, i: number) =>
    !threshold
      ? colors[i]
      : value >= threshold.error
        ? "var(--color-destructive)"
        : value >= threshold.warning
          ? "#e59521"
          : "var(--color-success)";
  return (
    <div className="space-y-2 mb-3 text-xs tabular-nums last:mb-0">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {series.map(({ label, points }, i) => {
          const point = points.find((p) => p.x === index);
          const value = point?.y;
          return (
            <div key={label} className="flex flex-wrap items-center gap-1.5">
              <span
                className="size-2 rounded-full"
                style={{ backgroundColor: color(value ?? 0, i) }}
              />
              <span className="text-muted-foreground">{label}</span>
              <strong className="text-sm font-semibold">
                {value == null ? "–" : Number(value.toFixed(2)) + unit}
              </strong>
              {point?.detail && (
                <span className="text-muted-foreground">{point.detail}</span>
              )}
            </div>
          );
        })}
      </div>
      <div
        className="relative h-20 cursor-crosshair border-y border-secondary"
        onPointerLeave={() => setCursor(undefined)}
        onPointerMove={(event) => {
          const rect = event.currentTarget.getBoundingClientRect();
          setCursor(
            Math.max(
              0,
              Math.min(
                count - 1,
                Math.floor((count * (event.clientX - rect.left)) / rect.width),
              ),
            ),
          );
        }}
      >
        <svg
          className="size-full"
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          aria-hidden
        >
          <path
            d="M0 50H100"
            className="stroke-secondary"
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
          />
          {series.map(({ label, points }, i) =>
            threshold || points.length === 1 ? (
              <g key={label}>
                {points.map((p) => {
                  const width = Math.min(4, 76 / count);
                  return (
                    <rect
                      key={p.x}
                      x={x(p.x) - width / 2}
                      y={y(p.y)}
                      width={width}
                      height={100 - y(p.y)}
                      rx={0.25}
                      fill={color(p.y, i)}
                    />
                  );
                })}
              </g>
            ) : (
              <polyline
                key={label}
                points={points.map((p) => x(p.x) + "," + y(p.y)).join(" ")}
                fill="none"
                stroke={colors[i]}
                strokeWidth="2"
                vectorEffect="non-scaling-stroke"
              />
            ),
          )}
          {cursor !== undefined && (
            <line
              x1={x(index)}
              x2={x(index)}
              y1="0"
              y2="100"
              className="stroke-primary"
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
      </div>
      <div className="flex justify-between text-[11px] text-muted-foreground">
        <span>{time(0)}</span>
        {cursor !== undefined ? (
          <span className="text-primary">{time(index)}</span>
        ) : (
          <span>{t("scale", { value: Number(max.toFixed(2)), unit })}</span>
        )}
        {count > 1 && <span>{time(count - 1)}</span>}
      </div>
    </div>
  );
}
