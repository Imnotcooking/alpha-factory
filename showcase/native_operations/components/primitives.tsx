import type { HTMLAttributes, ReactNode } from "react";

import { Icon, type IconName } from "@/components/icons";

export function GlassPanel({
  children,
  className = "",
  ...props
}: HTMLAttributes<HTMLElement> & { children: ReactNode }) {
  return (
    <section className={`glass-panel ${className}`.trim()} {...props}>
      {children}
    </section>
  );
}

export type SemanticTone = "success" | "warning" | "danger" | "info" | "neutral";

export function StatusBadge({
  children,
  tone = "neutral",
  icon,
  className = "",
}: {
  children: ReactNode;
  tone?: SemanticTone;
  icon?: IconName;
  className?: string;
}) {
  return (
    <span className={`status-badge status-${tone} ${className}`.trim()}>
      {icon ? <Icon name={icon} /> : null}
      {children}
    </span>
  );
}

export function MetricCard({
  exactValue,
  label,
  value,
  change,
  tone = "info",
  icon = "chart",
}: {
  label: string;
  exactValue?: string;
  value: string;
  change?: string;
  tone?: SemanticTone;
  icon?: IconName;
}) {
  return (
    <article className={`metric-card metric-${tone}`} aria-label={`${label}: ${exactValue ?? value}`}>
      <div className="metric-card-topline">
        <span>{label}</span>
        <span className="metric-icon"><Icon name={icon} /></span>
      </div>
      <strong title={exactValue}>{value}</strong>
      {change ? <small>{change}</small> : null}
    </article>
  );
}

export function SectionHeading({
  eyebrow,
  title,
  description,
  aside,
  headingId,
}: {
  eyebrow?: string;
  title: string;
  description?: string;
  aside?: ReactNode;
  headingId?: string;
}) {
  return (
    <div className="section-heading">
      <div>
        {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
        <h2 id={headingId}>{title}</h2>
        {description ? <p className="section-description">{description}</p> : null}
      </div>
      {aside ? <div className="section-aside">{aside}</div> : null}
    </div>
  );
}

export function LoadingSkeleton({ label }: { label: string }) {
  return (
    <div className="loading-shell" role="status" aria-live="polite">
      <span className="sr-only">{label}</span>
      <div className="skeleton skeleton-title" />
      <div className="metrics-grid">
        {[0, 1, 2, 3].map((item) => (
          <div className="skeleton skeleton-card" key={item} />
        ))}
      </div>
      <div className="skeleton skeleton-panel" />
    </div>
  );
}
