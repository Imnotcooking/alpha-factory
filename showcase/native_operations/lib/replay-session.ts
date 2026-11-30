"use client";
import { useSyncExternalStore } from "react";
import { fresh, market, type Replay } from "./operations-replay";

const storageKey = `alpha-factory.operations.${market.version}.3`;
const initial = fresh();
let current: Replay | undefined;
const listeners = new Set<() => void>();

function snapshot() {
  if (!current) {
    try {
      const saved = sessionStorage.getItem(storageKey);
      current = saved ? JSON.parse(saved) : fresh();
    } catch {
      current = fresh();
    }
  }
  return current!;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function updateReplay(update: (state: Replay) => Replay) {
  current = update(snapshot());
  try {
    sessionStorage.setItem(storageKey, JSON.stringify(current));
  } catch {
    // Replay still works within this page when browser storage is unavailable.
  }
  listeners.forEach((listener) => listener());
}

export function useReplay() {
  return useSyncExternalStore(subscribe, snapshot, () => initial);
}
