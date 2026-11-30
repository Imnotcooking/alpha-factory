// Long-only, fully funded allocations with fixed positions, caps and one-way turnover.
export type Limits = { current: number[]; lower: number[]; upper: number[]; turnover: number };
export const weightTolerance = 1e-8;
export const gapTolerance = 1e-7; // Annual variance, expressed in decimal-return units.
const eps = 1e-12;
export function dot(a: number[], b: number[]) {
  return a.reduce((sum, value, i) => sum + value * b[i], 0);
}
export function turnover(a: number[], b: number[]) {
  return a.reduce((sum, value, i) => sum + Math.abs(value - b[i]), 0) / 2;
}
export function feasible(w: number[], limits: Limits) {
  const tol = weightTolerance;
  return w.length === limits.current.length && w.every((v,i) =>
    Number.isFinite(v) && v >= limits.lower[i]-tol && v <= limits.upper[i]+tol) &&
    Math.abs(w.reduce((a,b) => a+b, 0)-1) <= tol && turnover(w,limits.current) <= limits.turnover+tol;
}

// Exact linear minimizer for these constraints. Fund mandatory cap reductions first,
// then move the remaining turnover from the dearest held asset to the cheapest room.
function cheapest(cost: number[], limits: Limits, tie?: number[]) {
  const {current, upper, lower} = limits;
  const order = current.map((_,i) => i).sort((i,j) => cost[i]-cost[j] || (tie ? tie[i]-tie[j] : i-j));
  const w = current.map((x,i) => Math.min(x, upper[i]));
  const mandatory = current.reduce((sum,x,i) => sum + x-w[i], 0);
  let deficit = mandatory;
  let budget = limits.turnover-mandatory;
  if (budget < -eps) throw Error('cap-turnover');
  for (const i of order) {
    const buy = Math.min(deficit, upper[i]-w[i]);
    w[i] += buy;
    deficit -= buy;
    if (deficit <= eps) break;
  }
  if (deficit > eps) throw Error('capacity');
  let lo = 0, hi = order.length-1;
  while (lo < hi && budget > eps) {
    const buy = order[lo], sell = order[hi];
    if (cost[buy] === cost[sell] && (!tie || tie[buy] >= tie[sell])) break;
    const move = Math.min(upper[buy]-w[buy], w[sell]-lower[sell], budget);
    w[buy] += move;
    w[sell] -= move;
    budget -= move;
    if (upper[buy]-w[buy] < eps) lo++;
    if (w[sell]-lower[sell] < eps) hi--;
  }
  return w;
}

function blend(a: number[], b: number[], share: number) {
  return a.map((v,i) => v + share*(b[i]-v));
}

// Supporting lines in the (return, linear cost) plane find the edge crossing
// the return floor. Its two vertices give the optimum by linear interpolation.
function targetOracle(cost: number[], mu: number[], target: number | null, limits: Limits) {
  let low = cheapest(cost, limits);
  if (target === null || dot(low,mu) >= target-eps) return low;
  let high = cheapest(mu.map(x => -x), limits, cost);
  if (dot(high,mu) < target-eps) throw Error('target');
  if (dot(high,mu) <= target+eps) return high;
  for (let step=0; step<100; step++) {
    const rLow = dot(low,mu), rHigh = dot(high,mu);
    const lambda = (dot(high,cost)-dot(low,cost))/(rHigh-rLow);
    const tilt = cost.map((v,i) => v-lambda*mu[i]);
    const vertex = cheapest(tilt,limits);
    if (dot(low,tilt)-dot(vertex,tilt) <= eps) {
      return blend(low,high,(target-rLow)/(rHigh-rLow));
    }
    const ret = dot(vertex,mu);
    if (Math.abs(ret-target) <= eps) return vertex;
    if (ret < target) low = vertex;
    else high = vertex;
  }
  throw Error('convergence');
}

export function estimate(w: number[], mu: number[], covariance: number[][]) {
  const variance = dot(w,covariance.map(row => dot(row,w)));
  if (!Number.isFinite(variance) || variance < -eps) throw Error('history');
  return {weights:w, ret:dot(w,mu), vol:Math.sqrt(Math.max(0,variance))};
}
export type Point = ReturnType<typeof estimate>;

// Pairwise conditional gradient, alternating corrections within the working set
// with a global linear minimization. The global gap bounds suboptimal variance.
export function minimumVariance(mu: number[], cov: number[][], limits: Limits, target: number | null) {
  let w = targetOracle(limits.current.map(() => 0),mu,target,limits);
  const active = [{vertex:w.slice(), mass:1}];
  for (let step=0; step<16000; step++) {
    const gradient = cov.map(row => 2*dot(row,w));
    let best = active[0], worst = active[0];
    let min = Infinity, max = -Infinity;
    for (const item of active) {
      const score = dot(gradient,item.vertex);
      if (score < min) { best=item; min=score; }
      if (score > max) { worst=item; max=score; }
    }
    if (max-min <= gapTolerance || step%16 === 0) {
      const vertex = targetOracle(gradient,mu,target,limits);
      const gap = dot(gradient,w)-dot(gradient,vertex);
      if (gap <= gapTolerance && gap >= -1e-9) {
        if (!feasible(w,limits) || (target !== null && dot(mu,w)<target-weightTolerance)) throw Error('constraint');
        return {...estimate(w,mu,cov),gap:Math.max(0,gap)};
      }
      if (dot(gradient,vertex)<min-eps) {
        best = active.find(item => item.vertex.every((v,i) => Math.abs(v-vertex[i])<eps)) ?? {vertex,mass:0};
        if (!best.mass) active.push(best);
      }
    }
    const direction = best.vertex.map((v,i) => v-worst.vertex[i]);
    const curvature = dot(direction,cov.map(row => 2*dot(row,direction)));
    const distance = curvature>0 ? Math.min(worst.mass, Math.max(0,-dot(gradient,direction)/curvature)) : worst.mass;
    w = w.map((v,i) => v+distance*direction[i]);
    best.mass += distance;
    worst.mass -= distance;
    if (worst.mass <= 0) active.splice(active.indexOf(worst),1);
  }
  throw Error('convergence');
}

export function curve(mu: number[], cov: number[][], limits: Limits) {
  const current = estimate(limits.current,mu,cov);
  const comparable = feasible(limits.current,limits);
  const minimum = minimumVariance(mu,cov,limits,null);
  const maximumReturn = dot(cheapest(mu.map(x=>-x),limits),mu);
  const targets = new Set<number>();
  for (let i=1; i<=8; i++) {
    if (maximumReturn > minimum.ret+eps) targets.add(minimum.ret+(maximumReturn-minimum.ret)*i/8);
  }
  if (comparable && current.ret > minimum.ret+eps) targets.add(current.ret);
  const solved = [minimum,...Array.from(targets).sort((a,b)=>a-b).map(r=>minimumVariance(mu,cov,limits,r))];
  // Refine the sampled frontier where it crosses the incumbent's risk ceiling.
  // Use only the feasible side of the bracket for the comparison.
  if (comparable) {
    const crossing = solved.findIndex(p=>p.vol>current.vol+eps);
    if (crossing>0) {
      let inside=solved[crossing-1], outside=solved[crossing];
      for (let i=0; i<20 && outside.ret-inside.ret>1e-6; i++) {
        const point=minimumVariance(mu,cov,limits,(inside.ret+outside.ret)/2);
        if (point.vol<=current.vol) inside=point;
        else outside=point;
      }
      if (inside.ret>solved[crossing-1].ret+eps) solved.splice(crossing,0,inside);
    }
  }
  // A singular covariance can give several portfolios identical risk. Keep the
  // highest return on a flat face (including the all-zero-variance case).
  const points = solved.filter((p,i)=>!solved.some((q,j)=>j!==i && q.ret>p.ret+eps && q.vol<=p.vol+eps));
  const atReturn = comparable ? points.find(p=>p.ret>=current.ret-eps*10) : undefined;
  const atRisk = comparable ? points.filter(p=>p.vol<=current.vol+eps).at(-1) : undefined;
  return {current,points,comparable,atReturn,atRisk};
}
