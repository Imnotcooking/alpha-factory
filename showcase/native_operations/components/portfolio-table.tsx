import type { ReactNode } from "react";
import styles from "./portfolio-pages.module.css";

export function Table({ children }: { children: ReactNode }) {
  return <div className="table-scroll" tabIndex={0} aria-label="Scrollable data table"><table className={styles.table}>{children}</table></div>;
}
