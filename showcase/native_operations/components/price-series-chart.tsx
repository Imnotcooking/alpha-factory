import type { NavPoint } from "@/lib/api-types";
import { formatDateTime, formatMoney, type Locale } from "@/lib/i18n";

const WIDTH = 720;
const HEIGHT = 274;
const PAD_X = 54;
const PAD_TOP = 24;
const PAD_BOTTOM = 38;

export function PriceSeriesChart({
  points,
  label,
  locale,
  description,
  priceSeries = false,
  unit,
}: {
  points: NavPoint[];
  label: string;
  locale: Locale;
  description: string;
  priceSeries?: boolean;
  unit?: "USD billions" | "percent";
}) {
  if (points.length === 0) return null;
  const values = points.map((point) => point.net_liquidation);
  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const padding = Math.max((maxValue - minValue) * 0.18, Math.abs(maxValue) * 0.01, 1);
  const domainMin = minValue - padding;
  const domainMax = maxValue + padding;
  const chartWidth = WIDTH - PAD_X * 2;
  const chartHeight = HEIGHT - PAD_TOP - PAD_BOTTOM;
  const x = (index: number) => PAD_X + (index / Math.max(points.length - 1, 1)) * chartWidth;
  const y = (value: number) => PAD_TOP + ((domainMax - value) / (domainMax - domainMin)) * chartHeight;
  const linePath = points.map((point, index) => `${index === 0 ? "M" : "L"}${x(index).toFixed(1)},${y(point.net_liquidation).toFixed(1)}`).join(" ");
  const areaPath = `${linePath} L${x(points.length - 1).toFixed(1)},${(PAD_TOP + chartHeight).toFixed(1)} L${x(0).toFixed(1)},${(PAD_TOP + chartHeight).toFixed(1)} Z`;
  const formatted = (value: number) => unit === "percent"
    ? new Intl.NumberFormat(locale,{style:"percent",maximumFractionDigits:2}).format(value/100)
    : unit === "USD billions" ? `$${value.toFixed(2)}bn`
      : formatMoney(value, points.at(-1)!.currency, locale, priceSeries ? { minimumFractionDigits: 2, maximumFractionDigits: 2 } : {});
  const tickDate = (date: string) => unit ? date.slice(0,4) : date.slice(5);
  const first = points[0];
  const last = points.at(-1) ?? first;
  const gridValues = [domainMin, (domainMin + domainMax) / 2, domainMax];

  return (
    <figure className="nav-chart" aria-label={description}>
      <div className="chart-summary">
        <div><span>{label}</span><strong>{formatted(last.net_liquidation)}</strong></div>
        <span>{priceSeries ? last.date : formatDateTime(last.as_of, locale)}</span>
      </div>
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-label={description}>
        {gridValues.map((value) => (
          <g key={value}>
            <line className="chart-gridline" x1={PAD_X} x2={WIDTH - PAD_X} y1={y(value)} y2={y(value)} />
            <text className="chart-axis-label" x={PAD_X - 10} y={y(value) + 4} textAnchor="end">
              {new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 2 }).format(value)}
            </text>
          </g>
        ))}
        <path className="chart-area" d={areaPath} />
        <path className="chart-line" d={linePath} />
        {points.map((point, index) => (
          <circle className="chart-point" cx={x(index)} cy={y(point.net_liquidation)} key={`${point.date}-${index}`} r={index === points.length - 1 ? 4.5 : 2.5} />
        ))}
        <text className="chart-axis-label" x={PAD_X} y={HEIGHT - 10}>{tickDate(first.date)}</text>
        <text className="chart-axis-label" x={WIDTH - PAD_X} y={HEIGHT - 10} textAnchor="end">{tickDate(last.date)}</text>
      </svg>
    </figure>
  );
}
