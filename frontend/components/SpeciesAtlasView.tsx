"use client";

import React, { useMemo, useState } from "react";
import { Search, ArrowUpRight, X } from "lucide-react";
import type { SampleImage, SpeciesItem } from "@/lib/types";

interface SpeciesAtlasViewProps {
  speciesList: SpeciesItem[];
  samples: SampleImage[];
  onTestSample: (sample: SampleImage) => void;
}

export function SpeciesAtlasView({
  speciesList,
  samples,
  onTestSample,
}: SpeciesAtlasViewProps) {
  const [query, setQuery] = useState("");

  const sampleBySpecies = useMemo(() => {
    const map = new Map<string, SampleImage>();
    samples.forEach((s) => map.set(s.species.toLowerCase(), s));
    return map;
  }, [samples]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return speciesList;
    return speciesList.filter(
      (s) =>
        s.id.toLowerCase().includes(q) ||
        s.english.toLowerCase().includes(q) ||
        s.bangla.toLowerCase().includes(q) ||
        s.scientific.toLowerCase().includes(q)
    );
  }, [speciesList, query]);

  return (
    <section className="rounded-xl bg-panel border border-line overflow-hidden">
      <div className="px-6 py-4 border-b border-line flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-[15px] font-semibold text-ink">
            Bangladeshi freshwater species catalog
          </h2>
          <p className="text-xs text-ink-secondary mt-0.5">
            Showing {filtered.length} of {speciesList.length || 28} trained classes with local, English, Bangla, and scientific binomial names.
          </p>
        </div>

        <div className="relative w-full sm:w-80">
          <Search
            className="h-4 w-4 text-ink-tertiary absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
            aria-hidden="true"
          />
          <input
            type="text"
            aria-label="Filter species by local, English, Bangla, or scientific name"
            placeholder="Filter by Ilish, carp, ইলিশ, Labeo..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="w-full rounded-lg border border-line-strong bg-canvas pl-9 pr-8 py-2 text-sm text-ink placeholder:text-ink-tertiary focus:bg-panel focus:border-brand transition-colors"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              aria-label="Clear search filter"
              className="absolute right-2.5 top-1/2 -translate-y-1/2 text-ink-tertiary hover:text-ink cursor-pointer p-0.5"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="py-16 px-6 text-center space-y-2">
          <p className="text-sm font-medium text-ink">
            No species match &ldquo;{query}&rdquo;
          </p>
          <p className="text-xs text-ink-secondary">
            Try searching by common English name, local transliteration, Bangla script, or Latin genus.
          </p>
          <button
            type="button"
            onClick={() => setQuery("")}
            className="mt-2 inline-flex items-center rounded-lg border border-line-strong px-3 py-1.5 text-xs font-medium text-ink hover:bg-subtle cursor-pointer"
          >
            Reset filter
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:gap-px bg-line">
          {filtered.map((sp, index) => {
            const matchingSample = sampleBySpecies.get(sp.id.toLowerCase());
            return (
              <div
                key={sp.id}
                className="bg-panel p-4 flex flex-col justify-between gap-3 hover:bg-canvas/70 transition-colors"
              >
                <div className="space-y-1">
                  <div className="flex items-baseline justify-between gap-2">
                    <h3 className="text-sm font-semibold text-ink">{sp.id}</h3>
                    <span className="font-mono tabular-data text-[11px] text-ink-tertiary">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                  </div>
                  <div className="text-xs text-ink-secondary">
                    {sp.english}{" "}
                    <span className="text-ink-tertiary">({sp.bangla})</span>
                  </div>
                  <div className="font-binomial text-xs text-ink-tertiary pt-0.5">
                    {sp.scientific}
                  </div>
                </div>

                {matchingSample && (
                  <button
                    type="button"
                    onClick={() => onTestSample(matchingSample)}
                    className="self-start inline-flex items-center gap-1 text-xs font-medium text-brand hover:text-brand-hover hover:underline cursor-pointer"
                  >
                    <span>Test held-out photo</span>
                    <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
