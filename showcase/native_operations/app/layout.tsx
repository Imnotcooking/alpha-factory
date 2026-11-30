import type { ReactNode } from "react";
import { Workspace } from "@/components/workspace";
import "./globals.css";

export const metadata = { title: "Alpha Factory · Portfolio Operations" };

export default function Layout({ children }: { children: ReactNode }) {
  return <html lang="en"><body><Workspace>{children}</Workspace></body></html>;
}
