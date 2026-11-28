export interface NavPoint {
  date: string;
  as_of: string;
  currency: string;
  net_liquidation: number;
  cash: number | null;
  daily_pnl: number | null;
  position_count: number;
}
