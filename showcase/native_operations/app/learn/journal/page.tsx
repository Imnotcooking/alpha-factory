import { Suspense } from "react";
import { JournalPage } from "@/components/records-pages";

export default function Page() {
  return <Suspense fallback={<p role="status">Loading replay journal…</p>}><JournalPage /></Suspense>;
}
