import Link from "next/link";
import { GlassPanel, SectionHeading } from "@/components/primitives";
import styles from "@/components/portfolio-pages.module.css";
export default function Learn() {
  return <div className={styles.stack}>
    <GlassPanel><SectionHeading eyebrow="Simulated data" title="Learn through replay"
      description="Compare a staged plan against its research rationale, then record what happened on a replay date."/>
      <Link className={styles.inlineLink} href="/learn/journal">Open Portfolio Journal →</Link></GlassPanel>
  </div>;
}
