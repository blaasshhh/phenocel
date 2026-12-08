import React from "react";
import { motion } from "motion/react";
import {
  Command,
  ShieldCheck,
  Sun,
  Moon,
  Cpu,
  SlidersHorizontal,
} from "lucide-react";
import type { ThemeMode } from "../types/api";
import { PhenoCelMonogram } from "./BrandMark";
import { SPRING_CRISP } from "../lib/presets";

export type MainTab = "atlas" | "benchmarks";

interface TopBarProps {
  activeTab: MainTab;
  onTabChange: (tab: MainTab) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  safeOnly: boolean;
  onToggleSafeOnly: () => void;
  onOpenCommandPalette: () => void;
  onOpenZeroShot: () => void;
  onOpenMobileRail?: () => void;
  version?: string;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onTabChange,
  theme,
  onToggleTheme,
  safeOnly,
  onToggleSafeOnly,
  onOpenCommandPalette,
  onOpenZeroShot,
  onOpenMobileRail,
  version,
}) => {
  return (
    <header
      className="relative z-30 flex h-12 shrink-0 items-center justify-between border-b px-3 sm:px-4"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      {/* Left: Brand + Primary Navigation */}
      <div className="flex min-w-0 items-center gap-2 sm:gap-5">
        <button
          type="button"
          onClick={() => onTabChange("atlas")}
          className="flex shrink-0 items-center gap-2 text-left transition-opacity hover:opacity-80"
          title="PhenoCel Spatial Atlas"
        >
          <PhenoCelMonogram size={20} />
          <div className="hidden items-baseline gap-1.5 sm:flex">
            <span className="text-[13px] font-semibold tracking-tight">
              PhenoCel
            </span>
            <span
              className="text-[11px] font-normal tracking-wide"
              style={{ color: "var(--ink-subtle)" }}
            >
              Spatial Atlas
            </span>
            {version && (
              <span
                className="font-mono-tabular hidden text-[10px] md:inline"
                style={{ color: "var(--ink-subtle)" }}
              >
                v{version}
              </span>
            )}
          </div>
        </button>

        <nav
          aria-label="Primary Views"
          className="flex items-center gap-1 rounded-md p-0.5"
          style={{
            backgroundColor: "var(--surface-muted)",
            border: "1px solid var(--border)",
          }}
        >
          {(
            [
              { id: "atlas", label: "Atlas" },
              { id: "benchmarks", label: "Benchmarks" },
            ] as const
          ).map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className="relative rounded-[5px] px-2 py-1 text-[11.5px] font-medium transition-colors sm:px-2.5 sm:text-[12px]"
                style={{
                  color: isActive ? "var(--ink)" : "var(--ink-muted)",
                }}
              >
                {isActive && (
                  <motion.span
                    layoutId="topbar-tab-indicator"
                    transition={SPRING_CRISP}
                    className="absolute inset-0 rounded-[5px]"
                    style={{
                      backgroundColor: "var(--surface)",
                      border: "1px solid var(--border)",
                    }}
                  />
                )}
                <span className="relative z-10">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Center: Command Palette Trigger */}
      <button
        type="button"
        onClick={onOpenCommandPalette}
        className="hidden h-7 w-64 items-center justify-between rounded-md px-2.5 text-[12px] transition-colors hover:border-[var(--border-strong)] md:flex lg:w-80"
        style={{
          backgroundColor: "var(--bg)",
          border: "1px solid var(--border)",
          color: "var(--ink-muted)",
        }}
        aria-label="Open Command Palette (Cmd+K)"
      >
        <span className="flex items-center gap-1.5 truncate">
          <Command className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">Jump to gene, drug, cohort, or target…</span>
        </span>
        <kbd
          className="font-mono-tabular rounded px-1.5 py-0.5 text-[10px]"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border)",
            color: "var(--ink-subtle)",
          }}
        >
          ⌘K
        </kbd>
      </button>

      {/* Right: Controls */}
      <div className="flex shrink-0 items-center gap-1 sm:gap-2">
        <button
          type="button"
          onClick={onOpenCommandPalette}
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md md:hidden"
          style={{
            backgroundColor: "var(--bg)",
            border: "1px solid var(--border)",
            color: "var(--ink-muted)",
          }}
          aria-label="Command Palette"
        >
          <Command className="h-3.5 w-3.5" />
        </button>

        {activeTab === "atlas" && (
          <button
            type="button"
            onClick={onToggleSafeOnly}
            aria-pressed={safeOnly}
            className="flex h-7 shrink-0 items-center justify-center gap-1 rounded-md px-1.5 text-[11.5px] font-medium whitespace-nowrap transition-colors sm:gap-1.5 sm:px-2.5"
            style={{
              backgroundColor: safeOnly
                ? "var(--accent-bio-soft)"
                : "var(--bg)",
              border: `1px solid ${
                safeOnly ? "var(--accent-bio)" : "var(--border)"
              }`,
              color: safeOnly ? "var(--accent-bio)" : "var(--ink-muted)",
            }}
            aria-label="Toggle Safe only filter (Szalai Z <= 3.0)"
            title="Filter out high-cytotoxicity confounders (Szalai Z > 3.0)"
          >
            <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
            <span className="hidden min-[430px]:inline">Safe</span>
            <span className="hidden sm:inline">only</span>
            <span
              className="font-mono-tabular hidden text-[10px] sm:inline"
              style={{ opacity: 0.78 }}
            >
              Z≤3
            </span>
          </button>
        )}

        <button
          type="button"
          onClick={onOpenZeroShot}
          className="hidden h-7 shrink-0 items-center gap-1.5 rounded-md px-2.5 text-[11.5px] font-medium whitespace-nowrap transition-colors hover:border-[var(--border-strong)] sm:flex"
          style={{
            backgroundColor: "var(--bg)",
            border: "1px solid var(--border)",
            color: "var(--ink-muted)",
          }}
          title="Zero-Shot OOD Simulation (BYO Modal / Local GPU)"
        >
          <Cpu className="h-3.5 w-3.5" />
          <span>Zero-Shot</span>
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          className="flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2 text-[11.5px] font-medium transition-colors hover:border-[var(--border-strong)]"
          style={{
            backgroundColor: "var(--bg)",
            border: "1px solid var(--border)",
            color: "var(--ink-muted)",
          }}
          aria-label={`Switch to ${theme === "stone" ? "Obsidian" : "Gallery Stone"} theme`}
          title={`Theme: ${theme === "stone" ? "Gallery Stone" : "Obsidian"}`}
        >
          {theme === "stone" ? (
            <>
              <Sun className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">Stone</span>
            </>
          ) : (
            <>
              <Moon className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">Obsidian</span>
            </>
          )}
        </button>

        {activeTab === "atlas" && onOpenMobileRail && (
          <button
            type="button"
            onClick={onOpenMobileRail}
            className="flex h-7 shrink-0 items-center gap-1 rounded-md px-2 text-[11.5px] font-medium whitespace-nowrap lg:hidden"
            style={{
              backgroundColor: "var(--bg)",
              border: "1px solid var(--border)",
              color: "var(--ink)",
            }}
            aria-label="Open Ranked Candidates Panel"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            <span>Ranks</span>
          </button>
        )}
      </div>
    </header>
  );
};
