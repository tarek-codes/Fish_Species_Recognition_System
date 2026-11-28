"use client";

import React from "react";
import { Activity, Clock, Cpu, Eye, Flame, Grid, Layers } from "lucide-react";
import type { ExplainResponse } from "@/lib/types";

interface ExplainPanelProps {
  data: ExplainResponse;
  loading?: boolean;
  onSelectTargetClass: (classIdx: number) => void;
}

export function ExplainPanel({
  data,
  loading = false,
  onSelectTargetClass,
}: ExplainPanelProps) {
  const maxAbsSpark = Math.max(
    0.001,
    ...data.embedding.sparkline.map((v) => Math.abs(v))
  );
  const maxContrib = Math.max(
    0.001,
    ...data.embedding.top_contributing_dims.map((d) =>
      Math.abs(d.logit_contribution)
    )
  );

  return (
    <div className="mt-6 pt-6 border-t border-line space-y-6">
      {/* Header & Class Switcher */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1 min-w-0">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-brand">
            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Grad-CAM &amp; Extracted Features</span>
          </div>
          <p className="text-xs text-ink-secondary">
            Explaining why{" "}
            <span className="font-semibold text-ink">{data.short_name}</span>{" "}
            scored{" "}
            <span className="font-semibold text-brand">
              {data.target_class.species} ({data.target_class.confidence_pct.toFixed(2)}%)
            </span>
          </p>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] font-mono text-ink-tertiary">
            <span className="inline-flex items-center gap-1">
              <Cpu className="h-3 w-3" aria-hidden="true" />
              {data.target_layer}
            </span>
            <span className="inline-flex items-center gap-1">
              <Clock className="h-3 w-3" aria-hidden="true" />
              {data.latency_ms} ms
            </span>
          </div>
          {data.explain_note && (
            <p className="text-[11px] text-ink-tertiary italic">
              {data.explain_note}
            </p>
          )}
        </div>

        {/* Inspect Top-1 / Top-2 / Top-3 Class Selector */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-ink-tertiary mr-0.5">
            Inspect class:
          </span>
          {data.top_k.map((item) => {
            const active = item.class_idx === data.target_class.class_idx;
            return (
              <button
                key={item.class_idx}
                type="button"
                disabled={loading}
                onClick={() => onSelectTargetClass(item.class_idx)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer disabled:opacity-50 ${
                  active
                    ? "bg-brand text-white"
                    : "bg-subtle text-ink-secondary hover:text-ink border border-line"
                }`}
              >
                #{item.rank} {item.species}
              </button>
            );
          })}
        </div>
      </div>

      {/* 1. Grad-CAM Visual Attention */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
            <Flame className="h-3.5 w-3.5 text-brand" aria-hidden="true" />
            <span>Grad-CAM Spatial Attention ({data.gradcam.spatial_grid})</span>
          </div>
          <div className="flex items-center gap-1.5 text-[10px] font-mono text-ink-tertiary">
            <span>Low</span>
            <span
              className="inline-block h-2 w-16 rounded-full"
              style={{
                background:
                  "linear-gradient(90deg, #12205f 0%, #1696af 25%, #b4de55 50%, #f98220 75%, #b91c1c 100%)",
              }}
            />
            <span>High</span>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          {[
            {
              label: "Model Input",
              sub: "Center-cropped RGB",
              src: data.gradcam.input_b64,
            },
            {
              label: "Grad-CAM Overlay",
              sub: "Regions driving prediction",
              src: data.gradcam.overlay_b64,
            },
            {
              label: "Attention Heatmap",
              sub: `Peak ${data.gradcam.peak_intensity.toFixed(2)}`,
              src: data.gradcam.heatmap_b64,
            },
          ].map((card) => (
            <div
              key={card.label}
              className="rounded-lg border border-line bg-canvas overflow-hidden"
            >
              <div className="aspect-square w-full bg-subtle flex items-center justify-center p-1.5">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={card.src}
                  alt={card.label}
                  className="h-full w-full object-contain rounded"
                />
              </div>
              <div className="px-2.5 py-1.5 border-t border-line bg-panel">
                <div className="text-xs font-semibold text-ink">
                  {card.label}
                </div>
                <div className="text-[11px] text-ink-tertiary">{card.sub}</div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 2. Top-6 Extracted Spatial Feature Maps */}
      <div className="space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
            <Grid className="h-3.5 w-3.5 text-brand" aria-hidden="true" />
            <span>Top-6 Most Influential Feature Maps</span>
          </div>
          <span className="text-[11px] text-ink-tertiary">
            Ranked by positive Grad-CAM channel contribution
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-2.5">
          {data.feature_maps.map((fm) => (
            <div
              key={fm.channel_idx}
              className="rounded-lg border border-line bg-canvas overflow-hidden"
              title={`Channel #${fm.channel_idx} | Grad weight: ${fm.grad_weight} | Mean act: ${fm.mean_activation} | Max act: ${fm.max_activation}`}
            >
              <div className="aspect-square w-full bg-subtle p-1">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={fm.image_b64}
                  alt={`Feature channel ${fm.channel_idx}`}
                  className="h-full w-full object-cover rounded"
                />
              </div>
              <div className="px-2 py-1.5 border-t border-line bg-panel space-y-0.5">
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className="font-semibold text-ink">
                    Ch #{fm.channel_idx}
                  </span>
                  <span className="text-brand font-semibold">
                    {fm.importance_pct.toFixed(1)}%
                  </span>
                </div>
                <div className="text-[10px] font-mono text-ink-tertiary truncate">
                  max {fm.max_activation.toFixed(2)}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 3. Extracted Embedding Fingerprint & Head Logit Contributors */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Backbone Embedding Fingerprint */}
        <div className="rounded-lg border border-line bg-canvas p-3.5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
              <Activity className="h-3.5 w-3.5 text-brand" aria-hidden="true" />
              <span>Extracted Embedding Fingerprint</span>
            </div>
            <span className="text-[11px] font-mono text-ink-tertiary">
              {data.embedding.backbone_dim}-d vector
            </span>
          </div>

          <dl className="grid grid-cols-4 gap-2 text-center">
            <div className="rounded-md bg-panel border border-line py-1.5 px-1">
              <dt className="text-[10px] text-ink-tertiary">L2 Norm</dt>
              <dd className="text-xs font-mono font-semibold text-ink">
                {data.embedding.l2_norm.toFixed(2)}
              </dd>
            </div>
            <div className="rounded-md bg-panel border border-line py-1.5 px-1">
              <dt className="text-[10px] text-ink-tertiary">Mean</dt>
              <dd className="text-xs font-mono font-semibold text-ink">
                {data.embedding.mean.toFixed(3)}
              </dd>
            </div>
            <div className="rounded-md bg-panel border border-line py-1.5 px-1">
              <dt className="text-[10px] text-ink-tertiary">Std</dt>
              <dd className="text-xs font-mono font-semibold text-ink">
                {data.embedding.std.toFixed(3)}
              </dd>
            </div>
            <div className="rounded-md bg-panel border border-line py-1.5 px-1">
              <dt className="text-[10px] text-ink-tertiary">Sparsity</dt>
              <dd className="text-xs font-mono font-semibold text-ink">
                {data.embedding.sparsity_pct.toFixed(1)}%
              </dd>
            </div>
          </dl>

          {/* 64-bin Sparkline Bar Chart */}
          <div className="space-y-1">
            <div className="h-16 w-full rounded-md bg-panel border border-line px-2 py-1.5 flex items-center gap-[2px]">
              {data.embedding.sparkline.map((val, i) => {
                const pct = Math.max(
                  6,
                  Math.round((Math.abs(val) / maxAbsSpark) * 100)
                );
                return (
                  <div
                    key={i}
                    className="flex-1 h-full flex items-end"
                    title={`Bin ${i + 1}/64: ${val.toFixed(4)}`}
                  >
                    <div
                      className={`w-full rounded-t-[1px] ${
                        val >= 0 ? "bg-brand/85" : "bg-ink-tertiary/45"
                      }`}
                      style={{ height: `${pct}%` }}
                    />
                  </div>
                );
              })}
            </div>
            <div className="flex items-center justify-between text-[10px] text-ink-tertiary font-mono">
              <span>Dim 0</span>
              <span>64-bin pooled profile (teal = +, gray = -)</span>
              <span>Dim {data.embedding.backbone_dim - 1}</span>
            </div>
          </div>
        </div>

        {/* Top Decision-Driving Head Dimensions */}
        {data.embedding.top_contributing_dims.length > 0 && (
          <div className="rounded-lg border border-line bg-canvas p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
                <Layers className="h-3.5 w-3.5 text-brand" aria-hidden="true" />
                <span>Top Logit-Driving Features</span>
              </div>
              <span className="text-[11px] font-mono text-ink-tertiary">
                {data.embedding.head_dim}-d head → {data.target_class.species}
              </span>
            </div>

            <div className="space-y-1.5">
              {data.embedding.top_contributing_dims.map((d) => {
                const widthPct = Math.min(
                  100,
                  Math.max(4, (Math.abs(d.logit_contribution) / maxContrib) * 100)
                );
                return (
                  <div
                    key={d.dim_idx}
                    className="grid grid-cols-12 items-center gap-2 text-[11px] font-mono"
                  >
                    <span className="col-span-3 text-ink-secondary">
                      Dim #{d.dim_idx}
                    </span>
                    <div className="col-span-6 h-2 rounded-full bg-subtle overflow-hidden">
                      <div
                        className="h-full rounded-full bg-brand"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                    <span className="col-span-3 text-right font-semibold text-brand">
                      +{d.logit_contribution.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
            <p className="text-[10px] text-ink-tertiary">
              Contribution = pre-logit activation × classifier weight for{" "}
              {data.target_class.species}.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
