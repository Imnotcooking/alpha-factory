"use client";

import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { Operations } from "@/components/operations";
import { evidence, instruments, market } from "@/lib/operations-replay";

function PlanPage() {
  const query = useSearchParams();
  const project = query.get("project");
  const instrument = query.get("instrument");
  const evidenceId = query.get("evidence");
  const factorId = query.get("factor");
  const record = query.get("record");
  const attached = Object.values(evidence).find((row) => row.evidence === evidenceId);
  const factor = attached?.id ?? factorId ?? record ?? undefined;
  const invalidHandoff = ["project", "instrument", "evidence", "factor", "record"].some(
    (key) => query.getAll(key).length > 1,
  ) || (project !== null && project !== market.project)
    || (instrument !== null && !Object.hasOwn(instruments, instrument))
    || (evidenceId !== null && (!attached || project === null || factorId === null || instrument === null))
    || (factor !== undefined && !Object.hasOwn(evidence, factor))
    || [factorId, record].some((requested) => requested !== null && requested !== factor);
  return <Operations section="plan" instrument={invalidHandoff ? undefined : instrument ?? undefined}
    attachedFactor={invalidHandoff ? undefined : factor} invalidHandoff={invalidHandoff} />;
}

export default function Page() {
  return <Suspense fallback={<p role="status">Loading fictional plan workspace…</p>}><PlanPage /></Suspense>;
}
