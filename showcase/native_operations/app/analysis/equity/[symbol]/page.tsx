import { CompanyPage } from "@/components/equity-pages";
import { market } from "@/lib/operations-replay";
export function generateStaticParams() {
  return market.instruments.filter(({symbol}) => Object.hasOwn(market.filings,symbol)).map(({ symbol }) => ({ symbol }));
}
export const dynamicParams = false;
export default async function Page({ params }: { params: Promise<{symbol:string}> }) {
  return <CompanyPage symbol={(await params).symbol} />;
}
