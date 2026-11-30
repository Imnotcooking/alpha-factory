import { frontierModel, type Settings } from './portfolio-frontier';
import type { CorrelationData } from './asset-correlation';
self.onmessage = ({data}: MessageEvent<{evidence:CorrelationData;settings:Settings}>) => {
  try { self.postMessage({result:frontierModel(data.evidence,data.settings)}); }
  catch (error) { self.postMessage({error:error instanceof Error ? error.message : 'convergence'}); }
};
