import { BarChart, LineChart, ScatterChart } from "echarts/charts";
import { AriaComponent, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Button } from "react-aria-components";
import { cssVar, useApp } from "../state";

echarts.use([LineChart, BarChart, ScatterChart, GridComponent, TooltipComponent, LegendComponent, MarkLineComponent, AriaComponent, CanvasRenderer]);

export type EOption = echarts.EChartsCoreOption;

/** Shared look: recessive grid and axes, text in text colours, tooltip on the surface. */
export function baseOption(): EOption {
  const text2 = cssVar("--text-2");
  const grid = cssVar("--grid");
  const axis = {
    axisLine: { lineStyle: { color: grid } },
    axisTick: { show: false },
    axisLabel: { color: text2, fontSize: 12 },
    splitLine: { lineStyle: { color: grid, width: 1 } },
    nameTextStyle: { color: text2, fontSize: 12 },
    nameLocation: "middle" as const,
  };
  return {
    animation: false,
    textStyle: { fontFamily: "system-ui, sans-serif" },
    grid: { left: 56, right: 20, top: 16, bottom: 44 },
    tooltip: {
      trigger: "axis",
      backgroundColor: cssVar("--surface"),
      borderColor: cssVar("--border-strong"),
      textStyle: { color: cssVar("--text"), fontSize: 12 },
      axisPointer: { type: "line", lineStyle: { color: text2, width: 1 } },
    },
    xAxis: { ...axis, nameGap: 28 },
    yAxis: { ...axis, nameGap: 42 },
    aria: { enabled: true },
  };
}

/**
 * A chart with a table alternative. `build` is called again when the theme
 * changes so that colours are read from the current theme.
 */
export function Chart({ build, deps, label, table, tall }: {
  build: () => EOption;
  deps: unknown[];
  label: string;
  table?: { head: string[]; rows: (string | number)[][] };
  tall?: boolean;
}) {
  const { theme } = useApp();
  const host = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const [asTable, setAsTable] = useState(false);

  useEffect(() => {
    if (asTable || !host.current) return;
    const c = echarts.init(host.current, undefined, { renderer: "canvas" });
    chart.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(host.current);
    return () => {
      ro.disconnect();
      c.dispose();
      chart.current = null;
    };
  }, [asTable]);

  useEffect(() => {
    chart.current?.setOption(build(), true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [theme, asTable, ...deps]);

  let body: ReactNode;
  if (asTable && table) {
    const rows = table.rows.length > 400 ? table.rows.filter((_, i) => i % Math.ceil(table.rows.length / 400) === 0) : table.rows;
    body = (
      // the keys make React use separate elements for the table and the chart: the chart
      // library empties its host element when it is disposed
      <div key="table" style={{ maxHeight: tall ? 320 : 260, overflow: "auto" }} tabIndex={0} role="region" aria-label={`${label}, as a table`}>
        <table className="plain num">
          <thead><tr>{table.head.map((h, i) => <th key={h} className={i ? "r" : ""}>{h}</th>)}</tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>{r.map((v, j) => <td key={j} className={j ? "r" : ""}>{v}</td>)}</tr>
            ))}
          </tbody>
        </table>
        {rows.length < table.rows.length && <p className="small muted">Showing {rows.length} of {table.rows.length} rows, evenly spaced.</p>}
      </div>
    );
  } else {
    body = <div key="chart" ref={host} className={`chart ${tall ? "tall" : ""}`} role="img" aria-label={label} />;
  }
  return (
    <div className="stack tight">
      {body}
      {table && (
        <div className="row end">
          <Button className="btn quiet small" onPress={() => setAsTable(!asTable)}>{asTable ? "Show chart" : "Show as table"}</Button>
        </div>
      )}
    </div>
  );
}
