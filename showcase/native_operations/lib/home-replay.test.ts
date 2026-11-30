import { describe, expect, it } from "vitest";
import { journalDayHref, projectJournalMarkers } from "./journal-markers";
import type { TimeScale } from "./nav-history";
import { events, filings } from "./replay-records";

describe("Home visitor journal", () => {
  it("links a saved summer replay session by the UTC session date", () => {
    const start = Date.parse("2025-07-01T00:00:00Z");
    const end = Date.parse("2025-07-02T00:00:00Z");
    const scale = { to: (at: number) => (at - start) / (end - start) } as TimeScale;
    const marks = projectJournalMarkers(
      ["2025-07-01", "2025-07-01", "2025-02-30"], [start, end], scale,
      [Date.parse("2025-07-01T23:55:00Z")], true,
    );
    expect(marks).toEqual([{
      day: "2025-07-01", at: (start + end) / 2, fraction: 0.5, hasObservation: true,
      href: "/learn/journal?date=2025-07-01",
    }]);
    expect(journalDayHref("2025-07-01&view=private")).toBe("/learn/journal?date=2025-07-01%26view%3Dprivate");
  });

  it("does not invent an issuer filing when an instrument has none", () => {
    expect(filings("SIM-FUND-MARKET")).toEqual([]);
    expect(events(["NOT-A-FILING-INSTRUMENT"])).toEqual([]);
  });
});
