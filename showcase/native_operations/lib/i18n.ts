import en from "@/messages/en.json";
import zhCN from "@/messages/zh-CN.json";

export type Locale = "en" | "zh-CN";
export type MessageCatalog = typeof en;

const catalogs: Record<Locale, MessageCatalog> = {
  en,
  "zh-CN": zhCN,
};

function lookup(catalog: MessageCatalog, path: string): unknown {
  return path.split(".").reduce<unknown>((value, segment) => {
    if (typeof value !== "object" || value === null || !(segment in value)) {
      throw new Error(`Missing translation: ${path}`);
    }
    return (value as Record<string, unknown>)[segment];
  }, catalog);
}

export function translate(
  locale: Locale,
  path: string,
  values: Record<string, string | number> = {},
): string {
  const message = lookup(catalogs[locale], path);
  if (typeof message !== "string") {
    throw new Error(`Translation is not a string: ${path}`);
  }
  return message.replace(/\{(\w+)\}/g, (match, key: string) =>
    key in values ? String(values[key]) : match,
  );
}

export function createTranslator(locale: Locale) {
  return (path: string, values?: Record<string, string | number>): string =>
    translate(locale, path, values);
}

export function formatMoney(
  value: number,
  currency: string,
  locale: Locale,
  options: Intl.NumberFormatOptions = {},
): string {
  return new Intl.NumberFormat(locale, {
    style: "currency",
    currency,
    currencyDisplay: "narrowSymbol",
    maximumFractionDigits: 0,
    ...options,
  }).format(value);
}

export function formatNumber(
  value: number,
  locale: Locale,
  options: Intl.NumberFormatOptions = {},
): string {
  return new Intl.NumberFormat(locale, options).format(value);
}

export function formatDateTime(value: string, locale: Locale): string {
  return new Intl.DateTimeFormat(locale, {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Asia/Shanghai",
  }).format(new Date(value));
}
