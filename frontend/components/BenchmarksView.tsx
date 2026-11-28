"use client";

import React, { useMemo, useState } from "react";
import { ArrowUpDown, Award } from "lucide-react";
import type { HealthInfo, MetricsResponse, ModelEntry } from "@/lib/types";

interface BenchmarksViewProps {
  health: HealthInfo | null;
  models: ModelEntry[];
  metricsData: MetricsResponse | null;
}

type SortKey =
  | "best_val_macro_f1"
  | "val_accuracy"
  | "val_lowest_class_f1"
  | "gpu_latency_ms"
  | "total_params";

export function BenchmarksView({
  health,
  models,
  metricsData,
}: BenchmarksViewProps) {
  const [sortKey, setSortKey] = useState<SortKey>("best_val_macro_f1");
  const [sortAsc, setSortAsc] = useState<boolean>(false);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      setSortAsc(key === "gpu_latency_ms" || key === "total_params");
    }
  };

  const sortedRuns = useMemo(() => {
    const list = [...(metricsData?.model_comparison ?? [])];
    list.sort((a, b) => {
      const diff = a[sortKey] - b[sortKey];
      return sortAsc ? diff : -diff;
    });
    return list;
  }, [metricsData, sortKey, sortAsc]);

  const sortedOod = useMemo(() => {
    const list = [...(metricsData?.ood_evaluation?.per_class ?? [])];
    list.sort((a, b) => b.accuracy - a.accuracy);
    return list;
  }, [metricsData]);

  return (
    <div className="space-y-6">
      {/* KPI Ledger Bar */}
      <section className="rounded-xl bg-panel border border-line grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 divide-x divide-line">
        <div className="p-5">
          <div className="text-xs font-medium text-ink-secondary">
            Held-out test Macro-F1
          </div>
          <div className="mt-1.5 text-2xl font-bold font-mono tabular-data text-brand">
            {health?.final_test_macro_f1?.toFixed(4) ?? "0.9985"}
          </div>
          <div className="mt-1 text-xs text-ink-tertiary">
            ViT-B/16 INT8 ONNX on final_test
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-ink-secondary">
            Deployed inference models
          </div>
          <div className="mt-1.5 text-2xl font-bold font-mono tabular-data text-ink">
            {models.length || 8}
          </div>
          <div className="mt-1 text-xs text-ink-tertiary">
            ONNX, PyTorch, Fusion, and V2 OOD
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-ink-secondary">
            Production ONNX footprint
          </div>
          <div className="mt-1.5 text-2xl font-bold font-mono tabular-data text-ink">
            {health?.onnx_size_mb ?? 83.25} MB
          </div>
          <div className="mt-1 text-xs text-ink-tertiary">
            Dynamic INT8 quantized weights
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs font-medium text-ink-secondary">
            Best external OOD Top-1
          </div>
          <div className="mt-1.5 text-2xl font-bold font-mono tabular-data text-compare">
            59.57%
          </div>
          <div className="mt-1 text-xs text-ink-tertiary">
            Across 747 unseen external photos
          </div>
        </div>
      </section>

      {/* Stage B & C Validation Leaderboard */}
      {sortedRuns.length > 0 && (
        <section className="rounded-xl bg-panel border border-line overflow-hidden">
          <div className="px-6 py-4 border-b border-line flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-[15px] font-semibold text-ink">
                Stage B and Stage C validation leaderboard
              </h2>
              <p className="text-xs text-ink-secondary mt-0.5">
                Click any metric column header to sort architectures by accuracy, latency, or size.
              </p>
            </div>
            <span className="text-xs font-mono tabular-data text-ink-tertiary">
              {sortedRuns.length} tracked runs
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="bg-subtle/70 border-b border-line text-xs text-ink-secondary">
                  <th className="py-2.5 pl-6 pr-3 font-medium">Model run</th>
                  <th className="py-2.5 px-3 font-medium">Stage</th>
                  <th className="py-2.5 px-3 font-medium">
                    <button
                      type="button"
                      onClick={() => handleSort("best_val_macro_f1")}
                      className="inline-flex items-center gap-1 hover:text-ink cursor-pointer"
                    >
                      Val Macro-F1
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th className="py-2.5 px-3 font-medium">
                    <button
                      type="button"
                      onClick={() => handleSort("val_accuracy")}
                      className="inline-flex items-center gap-1 hover:text-ink cursor-pointer"
                    >
                      Val Acc
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th className="py-2.5 px-3 font-medium">
                    <button
                      type="button"
                      onClick={() => handleSort("val_lowest_class_f1")}
                      className="inline-flex items-center gap-1 hover:text-ink cursor-pointer"
                    >
                      Worst-class F1
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th className="py-2.5 px-3 font-medium text-right">
                    <button
                      type="button"
                      onClick={() => handleSort("gpu_latency_ms")}
                      className="inline-flex items-center gap-1 hover:text-ink cursor-pointer"
                    >
                      GPU latency
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                  <th className="py-2.5 pl-3 pr-6 font-medium text-right">
                    <button
                      type="button"
                      onClick={() => handleSort("total_params")}
                      className="inline-flex items-center gap-1 hover:text-ink cursor-pointer"
                    >
                      Params
                      <ArrowUpDown className="h-3 w-3" aria-hidden="true" />
                    </button>
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {sortedRuns.map((m, idx) => {
                  const isTop =
                    idx === 0 && sortKey === "best_val_macro_f1" && !sortAsc;
                  return (
                    <tr
                      key={m.run_name}
                      className={`transition-colors ${
                        isTop ? "bg-brand-tint/45" : "hover:bg-canvas"
                      }`}
                    >
                      <td className="py-3 pl-6 pr-3 font-mono text-xs font-medium text-ink">
                        <div className="flex items-center gap-2">
                          <span>{m.run_name}</span>
                          {isTop && (
                            <span className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-sans font-medium bg-brand text-white">
                              <Award className="h-2.5 w-2.5" aria-hidden="true" />
                              Top
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-3 text-xs text-ink-secondary">
                        {m.stage}
                      </td>
                      <td className="py-3 px-3 font-mono tabular-data text-xs font-semibold text-brand">
                        {m.best_val_macro_f1.toFixed(4)}
                      </td>
                      <td className="py-3 px-3 font-mono tabular-data text-xs text-ink">
                        {(m.val_accuracy * 100).toFixed(2)}%
                      </td>
                      <td className="py-3 px-3 font-mono tabular-data text-xs text-ink-secondary">
                        {m.val_lowest_class_f1.toFixed(4)}
                      </td>
                      <td className="py-3 px-3 font-mono tabular-data text-xs text-right text-ink-secondary">
                        {m.gpu_latency_ms.toFixed(2)} ms
                      </td>
                      <td className="py-3 pl-3 pr-6 font-mono tabular-data text-xs text-right text-ink-secondary">
                        {(m.total_params / 1e6).toFixed(2)}M
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* External OOD Evaluation Breakdown */}
      {metricsData?.ood_evaluation && (
        <section className="rounded-xl bg-panel border border-line overflow-hidden">
          <div className="px-6 py-4 border-b border-line flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-[15px] font-semibold text-ink">
                External out-of-distribution (OOD) benchmark
              </h2>
              <p className="text-xs text-ink-secondary mt-0.5">
                {metricsData.ood_evaluation.dataset_name} (
                {metricsData.ood_evaluation.total_images} unseen external photos from independent sources)
              </p>
            </div>
            <div className="flex items-center gap-2 font-mono tabular-data text-xs">
              <span className="rounded-md bg-subtle px-2.5 py-1 text-ink">
                ONNX Top-1:{" "}
                {(metricsData.ood_evaluation.top1_accuracy * 100).toFixed(2)}%
              </span>
              <span className="rounded-md bg-subtle px-2.5 py-1 text-ink-secondary">
                Top-3:{" "}
                {(metricsData.ood_evaluation.top3_accuracy * 100).toFixed(2)}%
              </span>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="bg-subtle/70 border-b border-line text-xs text-ink-secondary">
                  <th className="py-2.5 pl-6 pr-3 font-medium">
                    External label
                  </th>
                  <th className="py-2.5 px-3 font-medium">Mapped class</th>
                  <th className="py-2.5 px-3 font-medium text-right">Images</th>
                  <th className="py-2.5 px-3 font-medium text-right">
                    Correct
                  </th>
                  <th className="py-2.5 px-3 font-medium w-48">
                    Top-1 accuracy
                  </th>
                  <th className="py-2.5 pl-3 pr-6 font-medium text-right">
                    Mean conf
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {sortedOod.map((row) => {
                  const pct = row.accuracy * 100;
                  return (
                    <tr
                      key={`${row.ood_class}_${row.mapped_class}`}
                      className="hover:bg-canvas transition-colors"
                    >
                      <td className="py-2.5 pl-6 pr-3 font-medium text-ink">
                        {row.ood_class}
                      </td>
                      <td className="py-2.5 px-3 text-ink-secondary">
                        {row.mapped_class}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-data text-xs text-ink-secondary">
                        {row.n}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-data text-xs text-ink">
                        {row.correct}
                      </td>
                      <td className="py-2.5 px-3">
                        <div className="flex items-center gap-2.5">
                          <div className="h-2 flex-1 rounded-full bg-subtle overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                pct >= 70
                                  ? "bg-brand"
                                  : pct >= 40
                                  ? "bg-[#d97706]"
                                  : "bg-danger"
                              }`}
                              style={{ width: `${Math.min(100, pct)}%` }}
                            />
                          </div>
                          <span className="font-mono tabular-data text-xs font-semibold text-ink w-12 text-right">
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 pl-3 pr-6 text-right font-mono tabular-data text-xs text-ink-secondary">
                        {row.mean_conf_pct.toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
