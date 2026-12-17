/** Small line icons drawn inline (24-unit grid, stroke follows the text colour). Decorative only. */
import type { ReactNode } from "react";

function Icon({ children, size = 18 }: { children: ReactNode; size?: number }) {
  return (
    <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      {children}
    </svg>
  );
}

/** The brand mark: three linked nodes, one of them lit. */
export function Logo() {
  return (
    <svg className="logo" width={30} height={30} viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect width="32" height="32" rx="9" fill="var(--accent)" />
      <path d="M10 21 L16 10 L23 19 Z" stroke="var(--accent-text)" strokeWidth="1.6" fill="none" opacity="0.75" />
      <circle cx="10" cy="21" r="3" fill="var(--accent-text)" />
      <circle cx="23" cy="19" r="3" fill="var(--accent-text)" />
      <circle cx="16" cy="10" r="3.4" fill="var(--series-orange)" stroke="var(--accent-text)" strokeWidth="1.4" />
    </svg>
  );
}

export const Compass = () => (
  <Icon><circle cx="12" cy="12" r="9" /><path d="m15.5 8.5-2 5-5 2 2-5z" /></Icon>
);
export const Moon = () => (
  <Icon><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" /></Icon>
);
export const Sun = () => (
  <Icon><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></Icon>
);
export const Check = () => (
  <Icon size={14}><path d="m5 12.5 4.5 4.5L19 7.5" /></Icon>
);
