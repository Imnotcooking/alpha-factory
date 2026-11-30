import { describe, expect, it } from "vitest";
import { comparePlan } from "./plan-comparison";
import { fresh, initialDraft, remainingCost, review, type PlanSide } from "./operations-replay";

function staged(side: PlanSide) {
  const state = fresh();
  const symbol = state.plans[0].symbol;
  const draft = initialDraft(state,symbol,undefined,side);
  const plan = review(state,symbol,draft);
  if (typeof plan === "string") throw new Error(plan);
  return {state,plan};
}

describe("plan comparison and funding", () => {
  it("marks estimated add exposure and reserves the maximum planned cost", () => {
    const {state,plan} = staged("add");
    const preview = comparePlan(state,plan);
    expect(preview.projectedShares).toBe(preview.current+preview.change);
    expect(preview.nextCash).toBe(state.cash-preview.adds);
    expect(preview.unreserved).toBe(state.cash-remainingCost(state.plans)-preview.adds);
    expect(preview.estimateNav).toBe(preview.nav+preview.change*preview.mark-preview.adds);
  });

  it("models trim proceeds without crediting buying power", () => {
    const {state,plan} = staged("trim");
    const preview = comparePlan(state,plan);
    expect(preview.change).toBeLessThan(0);
    expect(preview.projectedShares).toBe(preview.current+preview.change);
    expect(preview.nextCash).toBe(state.cash+preview.trims);
    expect(preview.unreserved).toBe(state.cash-remainingCost(state.plans));
    expect(preview.estimateNav).toBe(preview.nav+preview.change*preview.mark+preview.trims);
  });
});
