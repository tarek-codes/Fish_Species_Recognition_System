"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Upload,
  Layers,
  Sparkles,
  Trash2,
  AlertCircle,
  AlertTriangle,
  Clock,
  Cpu,
  Image as ImageIcon,
  Award,
  Check,
  RefreshCw,
  ClipboardPaste,
  Eye,
} from "lucide-react";
import {
  API_BASE,
  type CompareAllResponse,
  type ExplainResponse,
  type HealthInfo,
  type MetricsResponse,
  type ModelEntry,
  type SampleImage,
  type SinglePredictResult,
  type SpeciesItem,
  type UploadedItem,
} from "@/lib/types";
import { CompareTable } from "@/components/CompareTable";
import { BenchmarksView } from "@/components/BenchmarksView";
import { SpeciesAtlasView } from "@/components/SpeciesAtlasView";
import { ExplainPanel } from "@/components/ExplainPanel";

function FishLensMark() {
  return (
    <svg
      width="28"
      height="28"
      viewBox="0 0 28 28"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect width="28" height="28" rx="7" fill="#0B6E69" />
      <circle
        cx="14"
        cy="14"
        r="9.25"
        stroke="white"
        strokeOpacity="0.28"
        strokeWidth="1.25"
      />
      <path
        d="M8.5 14C10.5 11.1 13.7 10.2 17 11.4C18.3 11.9 19.3 12.8 20.1 14C19.3 15.2 18.3 16.1 17 16.6C13.7 17.8 10.5 16.9 8.5 14Z"
        fill="white"
      />
      <path d="M9.4 14L6.8 11.6V16.4L9.4 14Z" fill="white" />
      <circle cx="16.8" cy="13.5" r="0.9" fill="#0B6E69" />
    </svg>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function Home() {
  const [activeTab, setActiveTab] = useState<
    "identify" | "benchmarks" | "species"
  >("identify");

  // Models & API metadata
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>(
    "vit_customhead_onnx"
  );
  const [samples, setSamples] = useState<SampleImage[]>([]);
  const [speciesList, setSpeciesList] = useState<SpeciesItem[]>([]);
  const [metricsData, setMetricsData] = useState<MetricsResponse | null>(null);

  // Uploaded images state
  const [uploads, setUploads] = useState<UploadedItem[]>([]);
  const [activeUploadIdx, setActiveUploadIdx] = useState<number>(0);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Prediction states
  const [loadingSingle, setLoadingSingle] = useState(false);
  const [loadingCompare, setLoadingCompare] = useState(false);
  const [loadingExplain, setLoadingExplain] = useState(false);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [singleResults, setSingleResults] = useState<SinglePredictResult[]>([]);
  const [compareResult, setCompareResult] = useState<CompareAllResponse | null>(
    null
  );
  const [explainResult, setExplainResult] = useState<ExplainResponse | null>(
    null
  );

  const loadMetadata = useCallback(() => {
    fetch(`${API_BASE}/api/health`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d: HealthInfo | null) => d && setHealth(d))
      .catch(() => setHealth(null));

    fetch(`${API_BASE}/api/models`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.models) {
          setModels(d.models);
          if (d.default_model_id) setSelectedModelId(d.default_model_id);
        }
      })
      .catch(() => null);

    fetch(`${API_BASE}/api/samples`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d?.samples && setSamples(d.samples))
      .catch(() => null);

    fetch(`${API_BASE}/api/species`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d?.species && setSpeciesList(d.species))
      .catch(() => null);

    fetch(`${API_BASE}/api/metrics`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setMetricsData(d))
      .catch(() => null);
  }, []);

  useEffect(() => {
    loadMetadata();
  }, [loadMetadata]);

  const addFiles = useCallback((fileList: FileList | File[]): UploadedItem[] => {
    const arr = Array.from(fileList).filter((f) => f.type.startsWith("image/"));
    if (!arr.length) {
      setError("Only JPG, PNG, or WEBP image files are supported.");
      return [];
    }
    setError(null);
    setSingleResults([]);
    setCompareResult(null);
    setExplainResult(null);
    const items: UploadedItem[] = arr.map((file, idx) => ({
      id: `${Date.now()}_${idx}_${file.name}`,
      file,
      previewUrl: URL.createObjectURL(file),
    }));
    setUploads((prev) => {
      prev.forEach((u) => URL.revokeObjectURL(u.previewUrl));
      return items;
    });
    setActiveUploadIdx(0);
    return items;
  }, []);

  // Support Ctrl+V image paste anywhere in Identify mode
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (activeTab !== "identify") return;
      const files = Array.from(e.clipboardData?.files || []).filter((f) =>
        f.type.startsWith("image/")
      );
      if (files.length > 0) {
        addFiles(files);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [activeTab, addFiles]);

  const selectedModel =
    models.find((m) => m.id === selectedModelId) || models[0] || null;
  const activeUpload = uploads[activeUploadIdx] || null;
  const isBusy = loadingSingle || loadingCompare;

  const clearUploads = () => {
    uploads.forEach((u) => URL.revokeObjectURL(u.previewUrl));
    setUploads([]);
    setActiveUploadIdx(0);
    setSingleResults([]);
    setCompareResult(null);
    setExplainResult(null);
    setError(null);
  };

  const runCompareOnFile = async (file: File) => {
    setLoadingCompare(true);
    setError(null);
    setSingleResults([]);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/api/predict/compare-all?top_k=3`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(
          body.detail || `Comparison failed with status ${res.status}.`
        );
      }
      const data: CompareAllResponse = await res.json();
      setCompareResult(data);
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not reach the backend API on port 8000."
      );
    } finally {
      setLoadingCompare(false);
    }
  };

  const loadSamplePhoto = async (
    sample: SampleImage,
    autoCompare: boolean = false
  ) => {
    setError(null);
    setLoadingSampleId(sample.id);
    setActiveTab("identify");
    try {
      const res = await fetch(`${API_BASE}/api/samples/${sample.id}`);
      if (!res.ok) throw new Error("Sample photo could not be fetched.");
      const blob = await res.blob();
      const file = new File([blob], sample.filename, { type: "image/jpeg" });
      addFiles([file]);
      if (autoCompare) {
        await runCompareOnFile(file);
      }
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err.message : "Could not load sample photo."
      );
    } finally {
      setLoadingSampleId(null);
    }
  };

  const handlePredictSelected = async () => {
    if (!uploads.length) return;
    setLoadingSingle(true);
    setError(null);
    setCompareResult(null);
    setExplainResult(null);
    try {
      if (uploads.length === 1) {
        const form = new FormData();
        form.append("file", uploads[0].file);
        const res = await fetch(
          `${API_BASE}/api/predict?model_id=${encodeURIComponent(
            selectedModelId
          )}&top_k=3`,
          { method: "POST", body: form }
        );
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error(
            body.detail || `Inference failed with status ${res.status}.`
          );
        }
        const data: SinglePredictResult = await res.json();
        setSingleResults([data]);
      } else {
        const form = new FormData();
        uploads.forEach((u) => form.append("files", u.file));
        const res = await fetch(
          `${API_BASE}/api/predict/batch?model_id=${encodeURIComponent(
            selectedModelId
          )}&top_k=3`,
          { method: "POST", body: form }
        );
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          throw new Error(
            body.detail || `Batch inference failed with status ${res.status}.`
          );
        }
        const data = await res.json();
        setSingleResults(data.results || []);
      }
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? err.message
          : "Prediction request failed. Verify the FastAPI server is running on port 8000."
      );
    } finally {
      setLoadingSingle(false);
    }
  };

  const handleCompareAll = async () => {
    if (!activeUpload) return;
    setExplainResult(null);
    await runCompareOnFile(activeUpload.file);
  };

  const handleExplain = async (targetClassIdx?: number) => {
    if (!activeUpload) return;
    setLoadingExplain(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", activeUpload.file);
      const params = new URLSearchParams({ model_id: selectedModelId });
      if (targetClassIdx !== undefined) {
        params.set("target_class", String(targetClassIdx));
      }
      const res = await fetch(`${API_BASE}/api/explain?${params.toString()}`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(
          body.detail || `Explainability failed with status ${res.status}.`
        );
      }
      const data: ExplainResponse = await res.json();
      setExplainResult(data);
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not compute Grad-CAM & feature maps."
      );
    } finally {
      setLoadingExplain(false);
    }
  };

  const featuredSample =
    samples.find((s) => s.species.toLowerCase() === "ilish") || samples[0];

  const tabs = [
    { key: "identify" as const, label: "Identify", shortLabel: "Identify" },
    {
      key: "benchmarks" as const,
      label: "Benchmarks",
      shortLabel: "Benchmarks",
    },
    {
      key: "species" as const,
      label: `Species Atlas (${speciesList.length || 28})`,
      shortLabel: `Species (${speciesList.length || 28})`,
    },
  ];

  return (
    <div className="min-h-screen w-full max-w-full overflow-x-clip flex flex-col bg-canvas text-ink">
      {/* Responsive Workbench Top Bar */}
      <header className="sticky top-0 z-30 bg-panel border-b border-line">
        <div className="mx-auto max-w-[1360px] px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
          {/* Brand Mark */}
          <div className="flex items-center gap-2.5 shrink-0">
            <FishLensMark />
            <div className="flex items-baseline gap-2">
              <span className="text-[15px] font-bold tracking-tight text-ink">
                FishLens
              </span>
              <span className="hidden md:inline text-xs text-ink-tertiary">
                FreshWaterFishBD-28
              </span>
            </div>
          </div>

          {/* Desktop Tab Navigation */}
          <nav
            role="tablist"
            aria-label="Workbench sections"
            className="hidden sm:flex items-center h-full gap-2"
          >
            {tabs.map((tab) => {
              const active = activeTab === tab.key;
              return (
                <button
                  key={tab.key}
                  role="tab"
                  aria-selected={active}
                  type="button"
                  onClick={() => setActiveTab(tab.key)}
                  className={`relative h-full px-3 text-sm font-medium transition-colors cursor-pointer flex items-center whitespace-nowrap ${
                    active
                      ? "text-brand"
                      : "text-ink-secondary hover:text-ink"
                  }`}
                >
                  <span>{tab.label}</span>
                  {active && (
                    <span className="absolute inset-x-2 bottom-0 h-[2px] rounded-full bg-brand" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Backend Health Readout */}
          <div className="flex items-center shrink-0">
            {health ? (
              <div
                className="inline-flex items-center gap-2 rounded-lg bg-subtle border border-line px-2.5 py-1.5 text-xs font-medium text-ink"
                title={`Default model: ${health.default_model_name}`}
              >
                <span className="h-2 w-2 rounded-full bg-agree shrink-0" />
                <span className="font-mono tabular-data whitespace-nowrap">
                  {health.available_models_count} models
                </span>
                <span className="hidden lg:inline text-ink-tertiary font-mono text-[11px]">
                  {health.device.toUpperCase()}
                </span>
              </div>
            ) : (
              <button
                type="button"
                onClick={loadMetadata}
                className="inline-flex items-center gap-1.5 rounded-lg bg-danger-bg border border-danger-line px-2.5 py-1.5 text-xs font-medium text-danger hover:opacity-90 cursor-pointer whitespace-nowrap"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>API offline</span>
              </button>
            )}
          </div>
        </div>

        {/* Mobile Tab Strip (< sm) */}
        <nav
          role="tablist"
          aria-label="Workbench sections mobile"
          className="sm:hidden border-t border-line px-2 flex items-center justify-around bg-panel"
        >
          {tabs.map((tab) => {
            const active = activeTab === tab.key;
            return (
              <button
                key={tab.key}
                role="tab"
                aria-selected={active}
                type="button"
                onClick={() => setActiveTab(tab.key)}
                className={`relative py-2.5 px-2 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                  active ? "text-brand" : "text-ink-secondary"
                }`}
              >
                <span>{tab.shortLabel}</span>
                {active && (
                  <span className="absolute inset-x-1 bottom-0 h-[2px] rounded-full bg-brand" />
                )}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Content Container (Equal Left/Right Edges) */}
      <main className="flex-1 mx-auto w-full max-w-[1360px] px-4 sm:px-6 py-5">
        {activeTab === "identify" && (
          <div className="rounded-xl bg-panel border border-line shadow-[0_1px_2px_rgba(14,31,33,0.04)] overflow-hidden grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-line">
            {/* LEFT RAIL: Specimen Intake & Model Selection */}
            <section
              aria-label="Specimen input and model controls"
              className="lg:col-span-5 min-w-0 p-5 flex flex-col gap-4 bg-panel"
            >
              {/* Specimen Intake Header */}
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <h1 className="text-[15px] font-semibold text-ink">
                    Specimen photo
                  </h1>
                  <p className="text-xs text-ink-secondary mt-0.5">
                    Drop, browse, or paste (Ctrl+V) one or more fish images.
                  </p>
                </div>
                {uploads.length > 0 && (
                  <button
                    type="button"
                    onClick={clearUploads}
                    disabled={isBusy}
                    className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-ink-secondary hover:text-danger hover:bg-danger-bg transition-colors cursor-pointer disabled:opacity-50 shrink-0"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Clear</span>
                  </button>
                )}
              </div>

              {/* Dropzone / Active Photo Stage */}
              <div className="space-y-2.5 min-w-0">
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setIsDragging(false);
                    if (e.dataTransfer.files?.length) {
                      addFiles(e.dataTransfer.files);
                    }
                  }}
                  onClick={() => fileInputRef.current?.click()}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  aria-label="Upload fish image files"
                  className={`relative rounded-xl border transition-all duration-150 cursor-pointer overflow-hidden flex flex-col items-center justify-center min-h-[184px] ${
                    isDragging
                      ? "border-brand bg-brand-tint ring-2 ring-brand/20"
                      : activeUpload
                      ? "border-line bg-subtle hover:border-line-strong"
                      : "border-dashed border-line-strong bg-canvas hover:border-brand hover:bg-brand-tint/40"
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept="image/jpeg,image/png,image/webp"
                    className="hidden"
                    onChange={(e) => {
                      if (e.target.files?.length) addFiles(e.target.files);
                      e.target.value = "";
                    }}
                  />

                  {activeUpload ? (
                    <div className="w-full flex flex-col">
                      <div className="relative h-[196px] w-full flex items-center justify-center p-2.5 bg-subtle">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={activeUpload.previewUrl}
                          alt={activeUpload.file.name}
                          className="max-h-full max-w-full object-contain rounded-md"
                        />
                      </div>
                      <div className="px-3 py-1.5 bg-panel border-t border-line flex items-center justify-between gap-2 text-xs">
                        <span className="font-medium text-ink truncate">
                          {activeUpload.file.name}
                        </span>
                        <span className="font-mono tabular-data text-ink-tertiary shrink-0">
                          {formatBytes(activeUpload.file.size)}
                        </span>
                      </div>
                    </div>
                  ) : (
                    <div className="px-4 py-6 text-center space-y-2 max-w-full">
                      <div className="mx-auto h-9 w-9 rounded-lg bg-panel border border-line flex items-center justify-center text-brand shadow-[0_1px_2px_rgba(14,31,33,0.05)]">
                        <Upload className="h-4 w-4" aria-hidden="true" />
                      </div>
                      <div className="space-y-0.5">
                        <p className="text-sm font-semibold text-ink">
                          Drop fish photos here or click to browse
                        </p>
                        <p className="text-xs text-ink-secondary">
                          JPG, PNG, or WEBP · Single or batch upload
                        </p>
                      </div>
                      <div className="inline-flex items-center gap-1.5 text-[11px] text-ink-tertiary">
                        <ClipboardPaste className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                        <span>Supports clipboard paste</span>
                      </div>
                    </div>
                  )}
                </div>

                {/* Multi-image Thumbnail Strip */}
                {uploads.length > 1 && (
                  <div className="flex items-center gap-2 overflow-x-auto pb-1">
                    {uploads.map((item, idx) => (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setActiveUploadIdx(idx)}
                        className={`relative shrink-0 h-12 w-12 rounded-lg overflow-hidden border-2 transition cursor-pointer ${
                          idx === activeUploadIdx
                            ? "border-brand"
                            : "border-transparent opacity-70 hover:opacity-100"
                        }`}
                        aria-label={`Select uploaded image ${idx + 1}: ${item.file.name}`}
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={item.previewUrl}
                          alt={item.file.name}
                          className="h-full w-full object-cover"
                        />
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {/* Real-Photo Sample Specimen Strip */}
              {samples.length > 0 && (
                <div className="space-y-2 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-ink-secondary">
                      Held-out test specimens
                    </span>
                    <span className="text-[11px] text-ink-tertiary shrink-0">
                      Click to load
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    {samples.slice(0, 8).map((s) => {
                      const isSampleLoading = loadingSampleId === s.id;
                      const isActiveSample =
                        activeUpload?.file.name === s.filename;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          disabled={isBusy || isSampleLoading}
                          onClick={() => loadSamplePhoto(s, false)}
                          className={`group text-left rounded-lg overflow-hidden border transition-all duration-150 cursor-pointer disabled:opacity-60 min-w-0 ${
                            isActiveSample
                              ? "border-brand ring-1 ring-brand"
                              : "border-line hover:border-line-strong"
                          }`}
                        >
                          <div className="h-11 w-full overflow-hidden bg-subtle">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={`${API_BASE}/api/samples/${s.id}`}
                              alt={s.species}
                              loading="lazy"
                              className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                            />
                          </div>
                          <div className="px-2 py-1 bg-panel text-[11px] font-medium text-ink truncate">
                            {s.species}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Model Selector Section */}
              <div className="pt-4 border-t border-line space-y-2.5 min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="model-select"
                    className="text-sm font-semibold text-ink"
                  >
                    Classification model
                  </label>
                  {selectedModel?.is_default && (
                    <span className="inline-flex items-center gap-1 rounded-md bg-brand-tint border border-brand-line px-2 py-0.5 text-[11px] font-medium text-brand shrink-0">
                      <Award className="h-3 w-3" aria-hidden="true" />
                      Default best
                    </span>
                  )}
                </div>

                <select
                  id="model-select"
                  value={selectedModelId}
                  onChange={(e) => setSelectedModelId(e.target.value)}
                  disabled={isBusy || models.length === 0}
                  className="w-0 min-w-full rounded-lg border border-line-strong bg-panel px-3 py-2 text-sm font-medium text-ink hover:border-ink-tertiary focus:border-brand transition-colors cursor-pointer disabled:opacity-60 truncate"
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.short_name}
                      {m.val_macro_f1
                        ? ` — F1 ${m.val_macro_f1.toFixed(4)}`
                        : ` — ${m.stage}`}
                    </option>
                  ))}
                </select>

                {/* Aligned Technical Spec Strip */}
                {selectedModel && (
                  <div className="rounded-lg bg-canvas border border-line px-3 py-2.5 space-y-2">
                    <p className="text-xs text-ink-secondary leading-relaxed">
                      {selectedModel.description}
                    </p>
                    <dl className="grid grid-cols-4 gap-2 pt-2 border-t border-line">
                      <div>
                        <dt className="text-[11px] text-ink-tertiary">Val F1</dt>
                        <dd className="font-mono tabular-data text-xs font-semibold text-brand mt-0.5">
                          {selectedModel.val_macro_f1
                            ? selectedModel.val_macro_f1.toFixed(4)
                            : "—"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-[11px] text-ink-tertiary">
                          OOD Acc
                        </dt>
                        <dd className="font-mono tabular-data text-xs font-semibold text-ink mt-0.5">
                          {selectedModel.ood_top1_acc
                            ? `${(selectedModel.ood_top1_acc * 100).toFixed(1)}%`
                            : "—"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-[11px] text-ink-tertiary">Params</dt>
                        <dd className="font-mono tabular-data text-xs font-medium text-ink mt-0.5">
                          {selectedModel.params_m}M
                        </dd>
                      </div>
                      <div>
                        <dt className="text-[11px] text-ink-tertiary">Size</dt>
                        <dd className="font-mono tabular-data text-xs font-medium text-ink mt-0.5">
                          {selectedModel.size_mb} MB
                        </dd>
                      </div>
                    </dl>
                  </div>
                )}
              </div>

              {/* Primary & 1-Click Compare All Actions */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 pt-1">
                <button
                  type="button"
                  onClick={handlePredictSelected}
                  disabled={!uploads.length || isBusy}
                  className="h-10 rounded-lg bg-brand hover:bg-brand-hover active:scale-[0.99] disabled:bg-subtle disabled:text-ink-tertiary disabled:active:scale-100 text-white font-semibold text-sm px-4 transition-all duration-150 cursor-pointer flex items-center justify-center gap-2"
                >
                  <Sparkles className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="truncate">
                    {loadingSingle
                      ? "Identifying..."
                      : uploads.length > 1
                      ? `Identify (${uploads.length})`
                      : "Identify specimen"}
                  </span>
                </button>

                <button
                  type="button"
                  onClick={handleCompareAll}
                  disabled={!activeUpload || isBusy}
                  className="h-10 rounded-lg border border-compare-line bg-compare-tint hover:bg-[#dbeafe] active:scale-[0.99] disabled:border-line disabled:bg-canvas disabled:text-ink-tertiary disabled:active:scale-100 text-compare font-semibold text-sm px-4 transition-all duration-150 cursor-pointer flex items-center justify-center gap-2"
                >
                  <Layers className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span className="truncate">
                    {loadingCompare
                      ? "Comparing..."
                      : `Compare all ${models.length || 8}`}
                  </span>
                </button>
              </div>

              {/* Inline Actionable Error Alert */}
              {error && (
                <div
                  role="alert"
                  className="rounded-lg border border-danger-line bg-danger-bg p-3 flex items-start gap-2.5 text-xs text-danger"
                >
                  <AlertCircle
                    className="h-4 w-4 shrink-0 mt-0.5"
                    aria-hidden="true"
                  />
                  <div className="space-y-0.5">
                    <p className="font-semibold">Inference error</p>
                    <p className="leading-relaxed">{error}</p>
                  </div>
                </div>
              )}
            </section>

            {/* RIGHT WORKSPACE: Analysis & Multi-Model Consensus Desk */}
            <section
              aria-label="Classification results"
              className="lg:col-span-7 min-w-0 p-5 sm:p-6 flex flex-col bg-panel"
            >
              {/* Workspace Top Strip */}
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 mb-5 border-b border-line">
                <div className="min-w-0">
                  <h2 className="text-[15px] font-semibold text-ink">
                    {compareResult
                      ? "Multi-model comparison"
                      : singleResults.length > 1
                      ? `Batch identification (${singleResults.length} specimens)`
                      : "Identification output"}
                  </h2>
                  <p className="text-xs text-ink-secondary mt-0.5 truncate">
                    {compareResult
                      ? `Side-by-side predictions for ${compareResult.filename}`
                      : singleResults.length === 1
                      ? `${singleResults[0].model_name} · ${singleResults[0].device.toUpperCase()}`
                      : "Species taxonomy, calibrated confidence, and cross-model agreement."}
                  </p>
                </div>

                {singleResults.length === 1 && activeUpload && !loadingCompare && (
                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => handleExplain()}
                      disabled={loadingExplain}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-brand-line bg-brand-tint hover:opacity-90 px-3 py-1.5 text-xs font-semibold text-brand transition-colors cursor-pointer disabled:opacity-50"
                    >
                      <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>
                        {loadingExplain
                          ? "Computing Grad-CAM..."
                          : "Grad-CAM & Features"}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={handleCompareAll}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-compare-line bg-compare-tint hover:bg-[#dbeafe] px-3 py-1.5 text-xs font-semibold text-compare transition-colors cursor-pointer"
                    >
                      <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Compare all {models.length || 8} models</span>
                    </button>
                  </div>
                )}

                {compareResult && (
                  <button
                    type="button"
                    onClick={handlePredictSelected}
                    disabled={isBusy}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-line-strong bg-panel hover:bg-subtle px-3 py-1.5 text-xs font-medium text-ink transition-colors cursor-pointer shrink-0"
                  >
                    <Check className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Run active model only</span>
                  </button>
                )}
              </div>

              {/* Loading Skeleton State */}
              {isBusy && (
                <div
                  className="space-y-6 py-2"
                  aria-busy="true"
                  aria-live="polite"
                >
                  <div className="flex items-start justify-between gap-4 pb-5 border-b border-line">
                    <div className="space-y-2.5 flex-1">
                      <div className="skeleton-bar h-3.5 w-36 rounded" />
                      <div className="skeleton-bar h-7 w-56 rounded" />
                      <div className="skeleton-bar h-4 w-44 rounded" />
                    </div>
                    <div className="skeleton-bar h-10 w-24 rounded" />
                  </div>
                  <div className="space-y-3">
                    {Array.from({ length: loadingCompare ? 6 : 3 }).map(
                      (_, idx) => (
                        <div
                          key={idx}
                          className="flex items-center justify-between gap-4 py-2"
                        >
                          <div className="skeleton-bar h-4 w-40 rounded" />
                          <div className="skeleton-bar h-2.5 flex-1 rounded-full" />
                          <div className="skeleton-bar h-4 w-14 rounded" />
                        </div>
                      )
                    )}
                  </div>
                </div>
              )}

              {/* Empty State (Actionable & Balanced) */}
              {!isBusy && !singleResults.length && !compareResult && (
                <div className="flex-1 flex flex-col justify-center py-6 sm:px-4">
                  <div className="max-w-lg space-y-5">
                    <div className="h-10 w-10 rounded-lg bg-brand-tint border border-brand-line flex items-center justify-center text-brand">
                      <ImageIcon className="h-5 w-5" aria-hidden="true" />
                    </div>
                    <div className="space-y-1.5">
                      <h3 className="text-lg font-semibold text-ink">
                        {activeUpload
                          ? "Specimen ready for classification"
                          : "Upload a fish photo to begin"}
                      </h3>
                      <p className="text-sm text-ink-secondary leading-relaxed">
                        {activeUpload
                          ? `Run ${selectedModel?.short_name || "the default model"} for instant Top-3 probabilities, or compare all ${models.length || 8} models side by side to verify ensemble agreement.`
                          : "FishLens identifies 28 Bangladeshi freshwater species in English, Bangla, and Latin binomial nomenclature. The highest-scoring INT8 ONNX model is selected by default."}
                      </p>
                    </div>

                    {!activeUpload && featuredSample && (
                      <div className="pt-1 flex flex-wrap items-center gap-3">
                        <button
                          type="button"
                          onClick={() => loadSamplePhoto(featuredSample, true)}
                          className="inline-flex items-center gap-2 rounded-lg bg-brand hover:bg-brand-hover text-white text-sm font-semibold px-4 py-2.5 transition-colors cursor-pointer shadow-[0_1px_2px_rgba(11,110,105,0.2)]"
                        >
                          <Layers className="h-4 w-4" aria-hidden="true" />
                          <span>
                            Try {featuredSample.species} across all{" "}
                            {models.length || 8} models
                          </span>
                        </button>
                      </div>
                    )}

                    <dl className="grid grid-cols-3 gap-4 pt-5 border-t border-line">
                      <div>
                        <dt className="text-xs text-ink-tertiary">
                          Default model
                        </dt>
                        <dd className="text-sm font-semibold text-ink mt-0.5">
                          ViT-B/16 ONNX
                        </dd>
                      </div>
                      <div>
                        <dt className="text-xs text-ink-tertiary">
                          Held-out Macro-F1
                        </dt>
                        <dd className="font-mono tabular-data text-sm font-semibold text-brand mt-0.5">
                          {health?.final_test_macro_f1?.toFixed(4) ?? "0.9985"}
                        </dd>
                      </div>
                      <div>
                        <dt className="text-xs text-ink-tertiary">
                          Trained species
                        </dt>
                        <dd className="font-mono tabular-data text-sm font-semibold text-ink mt-0.5">
                          {health?.num_classes ?? 28} classes
                        </dd>
                      </div>
                    </dl>
                  </div>
                </div>
              )}

              {/* Single or Batch Selected-Model Results */}
              {!isBusy && singleResults.length > 0 && (
                <div className="divide-y divide-line">
                  {singleResults.map((res, idx) => (
                    <article
                      key={`${res.filename}_${idx}`}
                      className={idx > 0 ? "pt-6 mt-6 space-y-5" : "space-y-5"}
                    >
                      <div className="flex flex-wrap items-start justify-between gap-4">
                        <div className="flex items-start gap-3.5">
                          {uploads[idx] && singleResults.length > 1 && (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img
                              src={uploads[idx].previewUrl}
                              alt={res.filename || `Specimen ${idx + 1}`}
                              className="h-16 w-16 rounded-lg object-cover border border-line shrink-0"
                            />
                          )}
                          <div className="space-y-1">
                            <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                              <h3 className="text-2xl font-bold tracking-tight text-ink">
                                {res.top_prediction.species}
                              </h3>
                              <span className="text-base font-medium text-ink-secondary">
                                {res.top_prediction.english}
                              </span>
                              <span className="text-sm text-ink-tertiary">
                                ({res.top_prediction.bangla})
                              </span>
                            </div>
                            <p className="font-binomial text-sm text-ink-secondary">
                              {res.top_prediction.scientific}
                            </p>
                            <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-ink-tertiary font-mono tabular-data">
                              <span className="inline-flex items-center gap-1">
                                <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
                                {res.short_name}
                              </span>
                              <span className="inline-flex items-center gap-1">
                                <Clock className="h-3.5 w-3.5" aria-hidden="true" />
                                {res.latency_ms} ms
                              </span>
                              {res.image_dimensions && (
                                <span>
                                  {res.image_dimensions.width}×
                                  {res.image_dimensions.height}px
                                </span>
                              )}
                            </div>
                          </div>
                        </div>

                        <div className="text-right">
                          <div
                            className={`text-3xl font-bold font-mono tabular-data ${
                              res.is_uncertain ? "text-warn" : "text-brand"
                            }`}
                          >
                            {res.top_prediction.confidence_pct.toFixed(2)}%
                          </div>
                          <div className="text-xs text-ink-secondary mt-0.5">
                            Top-1 confidence
                          </div>
                        </div>
                      </div>

                      {res.is_uncertain && (
                        <div className="rounded-lg border border-warn-line bg-warn-bg px-4 py-3 flex items-start gap-2.5 text-xs text-warn">
                          <AlertTriangle
                            className="h-4 w-4 shrink-0 mt-0.5"
                            aria-hidden="true"
                          />
                          <div className="space-y-0.5">
                            <p className="font-semibold">
                              Low confidence (
                              {res.top_prediction.confidence_pct.toFixed(1)}% &lt;{" "}
                              {(res.confidence_threshold * 100).toFixed(0)}%
                              threshold)
                            </p>
                            <p className="leading-relaxed">
                              This photo may have unfamiliar lighting or background clutter. Run Compare all models or test an OOD-robust V2 model for a second opinion.
                            </p>
                          </div>
                        </div>
                      )}

                      {/* Top-3 Probability Distribution */}
                      <div className="space-y-3 pt-2">
                        <div className="text-xs font-medium text-ink-secondary">
                          Top-3 predicted classes
                        </div>
                        <div className="space-y-3">
                          {res.top_k.map((item) => (
                            <div key={item.species} className="space-y-1.5">
                              <div className="flex items-baseline justify-between gap-2 text-sm">
                                <div className="flex flex-wrap items-baseline gap-x-2">
                                  <span className="font-mono tabular-data text-xs text-ink-tertiary w-5">
                                    #{item.rank}
                                  </span>
                                  <span className="font-semibold text-ink">
                                    {item.species}
                                  </span>
                                  <span className="text-xs text-ink-secondary">
                                    {item.english} ({item.bangla})
                                  </span>
                                </div>
                                <span className="font-mono tabular-data text-xs font-semibold text-ink shrink-0">
                                  {item.confidence_pct.toFixed(2)}%
                                </span>
                              </div>
                              <div className="h-2 w-full rounded-full bg-subtle overflow-hidden">
                                <div
                                  className={`h-full rounded-full transition-all duration-300 ${
                                    item.rank === 1
                                      ? "bg-brand"
                                      : "bg-[#7ea8a4]"
                                  }`}
                                  style={{
                                    width: `${Math.min(100, item.confidence_pct)}%`,
                                  }}
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </article>
                  ))}
                  {singleResults.length === 1 && explainResult && (
                    <ExplainPanel
                      data={explainResult}
                      loading={loadingExplain}
                      onSelectTargetClass={(clsIdx) => handleExplain(clsIdx)}
                    />
                  )}
                </div>
              )}

              {/* 1-Click All-Model Comparison Output */}
              {!isBusy && compareResult && (
                <CompareTable
                  data={compareResult}
                  selectedModelId={selectedModelId}
                  onSelectModel={(id) => setSelectedModelId(id)}
                />
              )}
            </section>
          </div>
        )}

        {activeTab === "benchmarks" && (
          <BenchmarksView
            health={health}
            models={models}
            metricsData={metricsData}
          />
        )}

        {activeTab === "species" && (
          <SpeciesAtlasView
            speciesList={speciesList}
            samples={samples}
            onTestSample={(sample) => loadSamplePhoto(sample, false)}
          />
        )}
      </main>
    </div>
  );
}
