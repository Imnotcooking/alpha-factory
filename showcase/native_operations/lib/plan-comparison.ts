import { closeAt, remainingCost, remainingTrimShares, type Plan, type Replay } from "./operations-replay";

export function comparePlan(state: Replay, plan: Plan) {
  const direction = plan.side === "trim" ? -1 : 1;
  const nav = Math.round(state.points.at(-1)!.net_liquidation * 100);
  const current = state.positions.find(position => position.symbol === plan.symbol)?.shares ?? 0;
  const mark = closeAt(state, plan.symbol);
  const pending = state.plans.reduce((sum, other) => {
    if (other.symbol !== plan.symbol) return sum;
    const shares = other.levels.reduce((open, level) => open + (level.fill ? 0 : level.shares), 0);
    return sum + (other.side === "trim" ? -shares : shares);
  }, 0);
  const change = direction * plan.levels.reduce((sum,row) => sum + row.shares, 0);
  const limitValue = plan.levels.reduce((sum,row) => sum + row.limit * row.shares,0);
  const nextCash = state.cash - direction * limitValue;
  const projectedShares = current + change;
  // The displayed position is re-marked at today's replay close. The cash leg
  // assumes every draft level fills at its own limit with zero execution costs.
  const estimateNav = nav + change * mark - direction * limitValue;
  const reserves = remainingCost(state.plans);
  return {
    current, projectedShares, pending, mark, nav, estimateNav, change,
    cash: state.cash, reserves, adds: direction > 0 ? limitValue : 0,
    trims: direction < 0 ? limitValue : 0, nextCash,
    unreserved: state.cash - reserves - (direction > 0 ? limitValue : 0),
    heldToTrim: Math.max(0,current-remainingTrimShares(state.plans,plan.symbol)),
  };
}
