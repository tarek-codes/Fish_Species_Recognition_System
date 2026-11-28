"use client";

import React, { useState } from "react";
import {
  CheckCircle2,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Award,
  Clock,
} from "lucide-react";
import type { CompareAllResponse } from "@/lib/types";

interface CompareTableProps {
  data: CompareAllResponse;
  selectedModelId: string;
  onSelectModel: (modelId: string) => void;
}

export function CompareTable({
  data,
  selectedModelId,
  onSelectModel,
}: CompareTableProps) {
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const { consensus, results } = data;
  const isUnanimous = consensus.votes === consensus.total_models;

  const voteEntries = Object.entries(consensus.vote_breakdown).sort(
    (a, b) => b[1] - a[1]
  );

  return (
    <div className="space-y-5">
      {/* Consensus Summary Header */}
      <div className="border-b border-line pb-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-medium text-ink-secondary">
              <span>Ensemble consensus verdict</span>
              <span className="text-line-strong">/</span>
              <span className="font-mono tabular-data">
                {data.models_compared} models
              </span>
            </div>
            <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
              <h3 className="text-2xl font-bold tracking-tight text-ink">
                {consensus.species}
              </h3>
              <span className="text-base font-medium text-ink-secondary">
                {consensus.english}
              </span>
              <span className="text-sm text-ink-tertiary">
                ({consensus.bangla})
              </span>
            </div>
            <p className="font-binomial text-sm text-ink-secondary">
              {consensus.scientific}
            </p>
          </div>

          <div className="flex items-center gap-5">
            <div className="text-right">
              <div
                className={`text-2xl font-bold font-mono tabular-data ${
                  isUnanimous ? "text-agree" : "text-compare"
                }`}
              >
                {consensus.votes}/{consensus.total_models}
              </div>
              <div className="text-xs text-ink-secondary">
                {isUnanimous ? "Unanimous match" : "Majority agreement"}
              </div>
            </div>

            <div className="h-9 w-px bg-line" />

            <div className="text-right">
              <div className="text-2xl font-bold font-mono tabular-data text-ink">
                {consensus.avg_confidence_pct.toFixed(1)}%
              </div>
              <div className="text-xs text-ink-secondary">Mean confidence</div>
            </div>
          </div>
        </div>

        {/* Segmented Vote Share Bar */}
        <div className="space-y-2">
          <div
            className="flex h-2.5 w-full overflow-hidden rounded-full bg-subtle gap-0.5"
            role="img"
            aria-label={`Vote distribution: ${voteEntries
              .map(([sp, cnt]) => `${sp} ${cnt}`)
              .join(", ")}`}
          >
            {voteEntries.map(([sp, count]) => {
              const pct = (count / consensus.total_models) * 100;
              const isWinner = sp === consensus.species;
              return (
                <div
                  key={sp}
                  style={{ width: `${pct}%` }}
                  className={`h-full transition-all duration-300 ${
                    isWinner ? "bg-brand" : "bg-[#d97706]"
                  }`}
                  title={`${sp}: ${count} vote${count > 1 ? "s" : ""}`}
                />
              );
            })}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              {voteEntries.map(([sp, count]) => {
                const isWinner = sp === consensus.species;
                return (
                  <span
                    key={sp}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 font-medium border ${
                      isWinner
                        ? "bg-brand-tint text-brand border-brand-line"
                        : "bg-warn-bg text-warn border-warn-line"
                    }`}
                  >
                    <span>{sp}</span>
                    <span className="font-mono tabular-data opacity-80">
                      {count}/{consensus.total_models}
                    </span>
                  </span>
                );
              })}
            </div>
            <span className="inline-flex items-center gap-1 font-mono tabular-data text-ink-tertiary">
              <Clock className="h-3.5 w-3.5" aria-hidden="true" />
              {data.total_latency_ms} ms total
            </span>
          </div>
        </div>
      </div>

      {/* Per-Model Comparison Ledger */}
      <div className="overflow-x-auto -mx-5 sm:-mx-6 px-5 sm:px-6">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-line text-xs font-medium text-ink-tertiary">
              <th className="py-2.5 pr-3 font-medium">Model</th>
              <th className="py-2.5 px-3 font-medium">Top prediction</th>
              <th className="py-2.5 px-3 font-medium w-40">Confidence</th>
              <th className="py-2.5 px-3 font-medium hidden sm:table-cell">
                Runner-up
              </th>
              <th className="py-2.5 px-3 font-medium text-right">Latency</th>
              <th className="py-2.5 pl-3 font-medium text-right">Consensus</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line text-sm">
            {results.map((r) => {
              const isExpanded = expandedId === r.model_id;
              const isSelected = selectedModelId === r.model_id;
              const runnerUp = r.top_k[1];
              return (
                <React.Fragment key={r.model_id}>
                  <tr
                    onClick={() =>
                      setExpandedId(isExpanded ? null : r.model_id)
                    }
                    className={`group cursor-pointer transition-colors duration-150 ${
                      r.is_default
                        ? "bg-brand-tint/45 hover:bg-brand-tint/75"
                        : !r.agrees_with_consensus
                        ? "bg-warn-bg/60 hover:bg-warn-bg"
                        : "hover:bg-canvas"
                    }`}
                  >
                    <td className="py-3 pr-3 align-middle">
                      <div className="flex items-start gap-2">
                        <span className="mt-0.5 text-ink-tertiary group-hover:text-ink transition-colors">
                          {isExpanded ? (
                            <ChevronUp className="h-4 w-4" aria-hidden="true" />
                          ) : (
                            <ChevronDown className="h-4 w-4" aria-hidden="true" />
                          )}
                        </span>
                        <div>
                          <div className="flex items-center gap-1.5 font-semibold text-ink leading-snug">
                            <span>{r.short_name}</span>
                            {r.is_default && (
                              <span
                                className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium bg-brand text-white"
                                title="Default best model"
                              >
                                <Award className="h-3 w-3" aria-hidden="true" />
                                Best
                              </span>
                            )}
                          </div>
                          <div className="text-xs text-ink-tertiary font-mono tabular-data mt-0.5">
                            {r.family} · {r.params_m}M
                          </div>
                        </div>
                      </div>
                    </td>

                    <td className="py-3 px-3 align-middle">
                      <div className="font-semibold text-ink">
                        {r.top_prediction.species}
                      </div>
                      <div className="text-xs text-ink-secondary">
                        {r.top_prediction.english}
                      </div>
                    </td>

                    <td className="py-3 px-3 align-middle">
                      <div className="flex items-center gap-2.5">
                        <div className="h-2 flex-1 rounded-full bg-subtle overflow-hidden min-w-[64px]">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              r.agrees_with_consensus
                                ? "bg-brand"
                                : "bg-[#d97706]"
                            }`}
                            style={{
                              width: `${Math.min(
                                100,
                                r.top_prediction.confidence_pct
                              )}%`,
                            }}
                          />
                        </div>
                        <span className="font-mono tabular-data text-xs font-semibold text-ink w-12 text-right">
                          {r.top_prediction.confidence_pct.toFixed(1)}%
                        </span>
                      </div>
                    </td>

                    <td className="py-3 px-3 align-middle hidden sm:table-cell">
                      {runnerUp ? (
                        <div className="text-xs text-ink-secondary">
                          <span>{runnerUp.species}</span>{" "}
                          <span className="font-mono tabular-data text-ink-tertiary">
                            {runnerUp.confidence_pct.toFixed(1)}%
                          </span>
                        </div>
                      ) : (
                        <span className="text-xs text-ink-tertiary">—</span>
                      )}
                    </td>

                    <td className="py-3 px-3 align-middle text-right font-mono tabular-data text-xs text-ink-secondary">
                      {r.latency_ms} ms
                    </td>

                    <td className="py-3 pl-3 align-middle text-right">
                      {r.agrees_with_consensus ? (
                        <span className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-medium bg-agree-bg text-agree border border-agree-line">
                          <CheckCircle2
                            className="h-3.5 w-3.5"
                            aria-hidden="true"
                          />
                          Agrees
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-medium bg-warn-bg text-warn border border-warn-line">
                          <AlertTriangle
                            className="h-3.5 w-3.5"
                            aria-hidden="true"
                          />
                          Differs
                        </span>
                      )}
                    </td>
                  </tr>

                  {isExpanded && (
                    <tr className="bg-canvas/70">
                      <td colSpan={6} className="px-6 py-4">
                        <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
                          <div className="text-xs text-ink-secondary">
                            <span className="font-semibold text-ink">
                              {r.model_name}
                            </span>{" "}
                            — Top-3 class probabilities ({r.device.toUpperCase()})
                          </div>
                          {!isSelected && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onSelectModel(r.model_id);
                              }}
                              className="text-xs font-medium text-brand hover:underline cursor-pointer"
                            >
                              Use as active model
                            </button>
                          )}
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                          {r.top_k.map((item) => (
                            <div
                              key={item.species}
                              className="rounded-lg bg-panel border border-line px-3 py-2.5"
                            >
                              <div className="flex items-baseline justify-between gap-2">
                                <span className="text-xs font-semibold text-ink">
                                  #{item.rank} {item.species}
                                </span>
                                <span className="font-mono tabular-data text-xs font-semibold text-brand">
                                  {item.confidence_pct.toFixed(2)}%
                                </span>
                              </div>
                              <div className="text-xs text-ink-secondary mt-0.5">
                                {item.english} ({item.bangla})
                              </div>
                              <div className="font-binomial text-[11px] text-ink-tertiary mt-0.5">
                                {item.scientific}
                              </div>
                            </div>
                          ))}
                        </div>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-tertiary">
        Select any row to inspect that model&apos;s full Top-3 probabilities or switch it in as your active model.
      </p>
    </div>
  );
}
