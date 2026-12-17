import { getUnitSize } from "@/utils/storageUtil";

type StorageGraphProps = {
  used: number;
  total: number;
};
export function StorageGraph({ used, total }: StorageGraphProps) {
  const percent = total > 0 ? Math.round((used / total) * 100) : 0;
  return (
    <div className="flex w-full flex-col gap-2.5">
      <div className="flex w-full items-center justify-between gap-1">
        <div className="flex items-center gap-1">
          <div className="text-xs text-primary">{getUnitSize(used)}</div>
          <div className="text-xs text-primary">/</div>
          <div className="text-xs text-muted-foreground">
            {getUnitSize(total)}
          </div>
        </div>
        <div className="text-xs text-primary">{percent}%</div>
      </div>
      <div className="h-2.5 overflow-hidden rounded-full bg-secondary">
        <div
          className="h-full rounded-full bg-selected"
          style={{ width: percent + "%" }}
        />
      </div>
    </div>
  );
}
