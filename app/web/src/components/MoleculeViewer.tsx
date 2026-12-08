import React, { useEffect, useRef, useState } from "react";
import SmilesDrawer from "smiles-drawer";
import { Box, Layers, AlertCircle, RotateCcw } from "lucide-react";
import type { ThemeMode } from "../types/api";
import { fetchPubChem3DSdf, INCHIKEY_REGEX } from "../lib/api";

interface MoleculeViewerProps {
  smiles: string | null;
  inchikey: string | null;
  compoundName: string;
  theme: ThemeMode;
}

type MolViewMode = "2d" | "3d";

interface Viewer3DHandle {
  setBackgroundColor: (hex: string | number, a: number) => unknown;
  render: () => void;
  resize?: () => void;
  destroy?: () => void;
}

function buildSmilesTheme(theme: ThemeMode) {
  if (theme === "obsidian") {
    return {
      FOREGROUND: "#F3F3EF",
      BACKGROUND: "#121214",
      C: "#F3F3EF",
      O: "#F25C54",
      N: "#2DD4A0",
      F: "#A1A1A6",
      CL: "#2DD4A0",
      BR: "#E5A035",
      I: "#A1A1A6",
      P: "#E5A035",
      S: "#E5A035",
      B: "#A1A1A6",
      SI: "#A1A1A6",
      H: "#8C8C94",
    };
  }
  return {
    FOREGROUND: "#0F0F10",
    BACKGROUND: "#FFFFFF",
    C: "#0F0F10",
    O: "#D12E26",
    N: "#0A7F5A",
    F: "#52525B",
    CL: "#0A7F5A",
    BR: "#B45309",
    I: "#52525B",
    P: "#B45309",
    S: "#B45309",
    B: "#52525B",
    SI: "#52525B",
    H: "#71717A",
  };
}

export const MoleculeViewer: React.FC<MoleculeViewerProps> = ({
  smiles,
  inchikey,
  compoundName,
  theme,
}) => {
  const [viewMode, setViewMode] = useState<MolViewMode>("2d");
  const [drawError, setDrawError] = useState<string | null>(null);
  const [loading3D, setLoading3D] = useState(false);
  const [error3D, setError3D] = useState<string | null>(null);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const container3DRef = useRef<HTMLDivElement | null>(null);
  const viewer3DRef = useRef<Viewer3DHandle | null>(null);

  const validInchikey =
    typeof inchikey === "string" &&
    INCHIKEY_REGEX.test(inchikey.trim().toUpperCase());

  // Reset to offline 2D whenever compound changes (never auto-fetch PubChem!)
  useEffect(() => {
    setViewMode("2d");
    setError3D(null);
    setLoading3D(false);
  }, [smiles, inchikey]);

  // 2D ChemDraw-style offline SVG rendering via SmilesDrawer.SvgDrawer
  useEffect(() => {
    if (viewMode !== "2d") return;
    const svgEl = svgRef.current;
    if (!svgEl) return;

    while (svgEl.firstChild) {
      svgEl.removeChild(svgEl.firstChild);
    }

    if (!smiles || !smiles.trim()) {
      setDrawError("No canonical SMILES available for this perturbation.");
      return;
    }

    setDrawError(null);
    let cancelled = false;

    try {
      const palette = buildSmilesTheme(theme);
      const drawer = new SmilesDrawer.SvgDrawer({
        width: 440,
        height: 210,
        padding: 18,
        bondThickness: 1.35,
        bondLength: 16,
        shortBondLength: 0.82,
        bondSpacing: 3.4,
        fontSizeLarge: 7.5,
        fontSizeSmall: 5.2,
        compactDrawing: false,
        terminalCarbons: false,
        themes: {
          stone: palette,
          obsidian: palette,
        },
      });

      SmilesDrawer.parse(
        smiles.trim(),
        (tree) => {
          if (cancelled || !svgRef.current) return;
          try {
            drawer.draw(tree, svgRef.current, theme);
          } catch (err) {
            setDrawError(
              err instanceof Error ? err.message : "Failed to draw 2D structure.",
            );
          }
        },
        (err) => {
          if (!cancelled) {
            setDrawError(
              err instanceof Error
                ? `SMILES parse error: ${err.message}`
                : "Could not parse canonical SMILES.",
            );
          }
        },
      );
    } catch (err) {
      setDrawError(
        err instanceof Error ? err.message : "2D rendering failed.",
      );
    }

    return () => {
      cancelled = true;
    };
  }, [smiles, theme, viewMode]);

  // 3D on-demand conformer rendering via PubChem SDF + lazy 3Dmol.js
  useEffect(() => {
    if (viewMode !== "3d") {
      if (viewer3DRef.current) {
        try {
          viewer3DRef.current.destroy?.();
        } catch {
          // ignore
        }
        viewer3DRef.current = null;
      }
      return;
    }

    if (!validInchikey || !inchikey) {
      setError3D("Valid InChIKey required for on-demand PubChem 3D lookup.");
      setViewMode("2d");
      return;
    }

    const ac = new AbortController();
    let mounted = true;
    setLoading3D(true);
    setError3D(null);

    (async () => {
      try {
        const [sdfText, mol3dMod] = await Promise.all([
          fetchPubChem3DSdf(inchikey, ac.signal),
          import("3dmol"),
        ]);
        if (!mounted || !container3DRef.current) return;

        const createViewerFn =
          mol3dMod.createViewer ??
          (
            mol3dMod as unknown as {
              default?: { createViewer?: typeof mol3dMod.createViewer };
            }
          ).default?.createViewer;

        if (typeof createViewerFn !== "function") {
          throw new Error("3Dmol.js createViewer export unavailable.");
        }

        const el = container3DRef.current;
        el.innerHTML = "";
        const bgHex = theme === "obsidian" ? "#121214" : "#FFFFFF";
        const viewer = createViewerFn(el, {
          backgroundColor: bgHex,
          antialias: true,
        });
        viewer.addModel(sdfText, "sdf");
        viewer.setStyle(
          {},
          {
            stick: {
              radius: 0.14,
              colorscheme: theme === "obsidian" ? "Jmol" : "Jmol",
            },
            sphere: {
              scale: 0.26,
              colorscheme: "Jmol",
            },
          },
        );
        viewer.setBackgroundColor(bgHex, 1.0);
        viewer.zoomTo();
        viewer.render();
        viewer3DRef.current = viewer as unknown as Viewer3DHandle;
      } catch (err) {
        if (!mounted || ac.signal.aborted) return;
        const msg =
          err instanceof Error
            ? err.message
            : "Offline or PubChem 3D conformer unavailable.";
        setError3D(msg);
        setViewMode("2d");
      } finally {
        if (mounted) setLoading3D(false);
      }
    })();

    return () => {
      mounted = false;
      ac.abort();
      if (viewer3DRef.current) {
        try {
          viewer3DRef.current.destroy?.();
        } catch {
          // ignore
        }
        viewer3DRef.current = null;
      }
    };
    // Theme updates are handled smoothly in the dedicated effect below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewMode, inchikey, validInchikey]);

  // Live theme synchronization for active 3Dmol viewer
  useEffect(() => {
    if (viewMode !== "3d" || !viewer3DRef.current) return;
    const bgHex = theme === "obsidian" ? "#121214" : "#FFFFFF";
    try {
      viewer3DRef.current.setBackgroundColor(bgHex, 1.0);
      viewer3DRef.current.render();
    } catch {
      // ignore
    }
  }, [theme, viewMode]);

  return (
    <div
      className="overflow-hidden rounded-[3px]"
      style={{
        backgroundColor: "var(--surface)",
        border: "1px solid var(--border)",
      }}
    >
      {/* Clean Hairline Header Strip */}
      <div
        className="flex items-center justify-between gap-2 border-b px-3 py-2"
        style={{
          borderColor: "var(--border)",
          backgroundColor: "var(--surface)",
        }}
      >
        <span
          className="font-mono-tabular truncate text-[9.5px] uppercase tracking-[0.12em]"
          style={{ color: "var(--ink-subtle)" }}
        >
          {viewMode === "2d"
            ? "2D · Offline SmilesDrawer"
            : "3D · PubChem SDF + 3Dmol.js"}
        </span>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={() => setViewMode("2d")}
            className="flex shrink-0 cursor-pointer items-center gap-1 rounded-[3px] px-2 py-0.5 text-[10px] font-medium whitespace-nowrap transition-colors"
            style={{
              backgroundColor:
                viewMode === "2d" ? "var(--bg)" : "transparent",
              border:
                viewMode === "2d"
                  ? "1px solid var(--border-strong)"
                  : "1px solid transparent",
              color: viewMode === "2d" ? "var(--ink)" : "var(--ink-muted)",
            }}
          >
            <Layers className="h-3 w-3 shrink-0" />
            <span>2D</span>
          </button>
          <button
            type="button"
            disabled={!validInchikey}
            onClick={() => setViewMode("3d")}
            className="flex shrink-0 cursor-pointer items-center gap-1 rounded-[3px] px-2 py-0.5 text-[10px] font-medium whitespace-nowrap transition-colors disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              backgroundColor:
                viewMode === "3d" ? "var(--bg)" : "transparent",
              border:
                viewMode === "3d"
                  ? "1px solid var(--accent-bio)"
                  : "1px solid transparent",
              color:
                viewMode === "3d" ? "var(--accent-bio)" : "var(--ink-muted)",
            }}
            title={
              validInchikey
                ? "Fetch 3D conformer on demand from PubChem (sends InChIKey)"
                : "Valid InChIKey not available for 3D conformer"
            }
          >
            <Box className="h-3 w-3" />
            <span>3D Conformer</span>
          </button>
        </div>
      </div>

      {/* Viewport */}
      <div
        className="relative flex h-[214px] w-full items-center justify-center"
        style={{ backgroundColor: "var(--surface)" }}
      >
        {viewMode === "2d" ? (
          drawError ? (
            <div
              className="flex flex-col items-center gap-1.5 px-4 text-center text-[11.5px]"
              style={{ color: "var(--ink-muted)" }}
            >
              <AlertCircle className="h-4 w-4" />
              <span>{drawError}</span>
            </div>
          ) : (
            <svg
              ref={svgRef}
              width="440"
              height="210"
              viewBox="0 0 440 210"
              role="img"
              aria-label={`2D chemical structure of ${compoundName}`}
              className="h-full w-full max-w-[440px]"
            />
          )
        ) : (
          <>
            <div
              ref={container3DRef}
              className="h-full w-full"
              style={{ position: "relative" }}
              aria-label={`3D conformer of ${compoundName}`}
            />
            {loading3D && (
              <div
                className="absolute inset-0 flex flex-col items-center justify-center gap-1.5 text-[11.5px]"
                style={{
                  backgroundColor: "var(--surface)",
                  color: "var(--ink-muted)",
                }}
              >
                <RotateCcw className="h-4 w-4 animate-spin" />
                <span className="font-mono-tabular">
                  Fetching 3D SDF from PubChem…
                </span>
              </div>
            )}
          </>
        )}
      </div>

      {/* Disclosure / Fallback Footer */}
      {viewMode === "3d" && (
        <div
          className="border-t px-3 py-2 text-[9.5px] leading-snug"
          style={{
            borderColor: "var(--border)",
            backgroundColor: "var(--bg)",
            color: "var(--ink-subtle)",
          }}
        >
          External PubChem disclosure: 3D conformer fetched directly in your
          browser via <span className="font-mono-tabular">pubchem.ncbi.nlm.nih.gov</span>{" "}
          using InChIKey (cached in session memory; drag to rotate, scroll to zoom).
        </div>
      )}
      {error3D && viewMode === "2d" && (
        <div
          className="border-t px-3 py-2 text-[10px]"
          style={{ borderColor: "var(--border)", color: "var(--ink-muted)" }}
        >
          <div className="border-l-2 pl-2.5" style={{ borderColor: "var(--accent-warn)" }}>
            3D conformer unavailable — showing offline 2D structure. ({error3D})
          </div>
        </div>
      )}
    </div>
  );
};
