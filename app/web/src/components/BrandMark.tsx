import React from "react";

export const PhenoCelMonogram: React.FC<{ size?: number; className?: string }> = ({
  size = 20,
  className = "",
}) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    aria-hidden="true"
    className={className}
  >
    {/* Outer optical calibration reticle */}
    <circle
      cx="12"
      cy="12"
      r="9.25"
      stroke="currentColor"
      strokeWidth="1"
      strokeOpacity="0.88"
    />
    {/* Twin lineage arcs (k562_aligned <-> tahoe_solid) */}
    <path
      d="M 6.2 14.8 A 6.4 6.4 0 0 1 14.8 6.2"
      stroke="var(--accent-bio)"
      strokeWidth="1.25"
      strokeLinecap="round"
    />
    <path
      d="M 17.8 9.2 A 6.4 6.4 0 0 1 9.2 17.8"
      stroke="currentColor"
      strokeWidth="1"
      strokeOpacity="0.65"
      strokeLinecap="round"
    />
    {/* Cardinal optical crosshairs */}
    <line x1="12" y1="1.25" x2="12" y2="4.25" stroke="currentColor" strokeWidth="1" />
    <line x1="12" y1="19.75" x2="12" y2="22.75" stroke="currentColor" strokeWidth="1" />
    <line x1="1.25" y1="12" x2="4.25" y2="12" stroke="currentColor" strokeWidth="1" />
    <line x1="19.75" y1="12" x2="22.75" y2="12" stroke="currentColor" strokeWidth="1" />
    {/* Nucleus focus point */}
    <circle cx="12" cy="12" r="1.75" fill="var(--accent-bio)" />
  </svg>
);

export const PaperGrainOverlay: React.FC = () => (
  <svg
    aria-hidden="true"
    className="pointer-events-none fixed inset-0 z-50 h-full w-full"
    style={{ opacity: 0.025 }}
  >
    <filter id="phenocel-mineral-grain">
      <feTurbulence
        type="fractalNoise"
        baseFrequency="0.82"
        numOctaves="3"
        stitchTiles="stitch"
      />
      <feColorMatrix type="saturate" values="0" />
    </filter>
    <rect width="100%" height="100%" filter="url(#phenocel-mineral-grain)" />
  </svg>
);
