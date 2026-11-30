export type CompanyNode = { id: string; name: string; ticker: string; listing: string };
export type CompanyEdge = {
  id: string; from: string; to: string; role: "supplier" | "customer" | "competitor";
  label: string; source: string; date: string; status: "verified" | "proposed";
};
export type IndustryStage = { label: string; sector: string; order: number; track: "main" | "support" };
export type IndustryEdge = CompanyEdge & { fromStage: string; toStage: string; kind: string; direct: boolean; core_for_focus?: boolean };
export type IndustryChain = {
  focus: string; documented_paths?: string[][]; curated_only?: boolean; restricted_edges?: string[];
  stages: Record<string, IndustryStage>; nodes: CompanyNode[]; edges: IndustryEdge[]; labels: Record<string, string>;
};

export function safeEvidence(value: string) {
  try { const url = new URL(value); return url.protocol === "https:" && !url.username && !url.password ? url.href : null; } catch { return null; }
}
