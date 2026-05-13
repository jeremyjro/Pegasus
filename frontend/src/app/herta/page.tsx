"use client";

/**
 * /herta — v2 ranker UI.
 *
 * Lets the operator paste 1+ candidate drafts + a creator handle,
 * and see them ranked by per-creator centroid score (the actual v2
 * ranker). Operator can also click "Inspect" on any post to fetch
 * the slow critic surface (Aglaea voice flags + Irontomb anchor
 * reactions + hook neighborhood numbers) for a deeper read.
 *
 * Why this is much simpler than the LightGBM v1 version:
 *
 *   v1 had a composite score_pct that was wrong ~40% of the time
 *   (median per-client Spearman ρ ≈ 0.29). It needed a full operator
 *   tool around it (subset+order optimizer, batch outcomes, etc.)
 *   to compensate for the noisy underlying signal.
 *
 *   v2 surfaces a meaningful number per post (centroid_score) and
 *   lets the operator decide. No fake aggregate, no optimizer
 *   chasing a metric we can't trust.
 *
 * Cross-creator caveat: centroid scores are per-creator. Don't
 * compare Heather's +0.14 vs Sachil's −0.01 as if Heather's post
 * is 14× better — they live in different baselines.
 */

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";

import { hertaApi } from "@/lib/api";
import type {
  HertaInspectPerPost,
  HertaInspectResponse,
  HertaQueueResponse,
  HertaRankPerPost,
  HertaRankResponse,
} from "@/lib/api";

type Draft = { id: string; text: string };

const newDraftId = () =>
  `d_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;

function fmtScore(s: number | null | undefined): string {
  if (s === null || s === undefined) return "—";
  const sign = s >= 0 ? "+" : "";
  return `${sign}${s.toFixed(3)}`;
}

function scoreColor(s: number | null | undefined): string {
  if (s === null || s === undefined) return "text-stone-500";
  if (s >= 0.08) return "text-emerald-600";
  if (s >= 0.02) return "text-emerald-500";
  if (s >= -0.02) return "text-stone-500";
  if (s >= -0.08) return "text-orange-500";
  return "text-red-600";
}

export default function HertaPage() {
  const [creator, setCreator] = useState("");
  const [drafts, setDrafts] = useState<Draft[]>([
    { id: newDraftId(), text: "" },
  ]);
  const [clientSlug, setClientSlug] = useState<string | null>(null);

  const [ranking, setRanking] = useState<HertaRankResponse | null>(null);
  const [ranking_busy, setRankingBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Per-post inspect cache (key = post_index)
  const [inspecting, setInspecting] = useState<Set<number>>(new Set());
  const [inspections, setInspections] = useState<Record<number, HertaInspectPerPost>>({});

  // Queue auto-load (homepage stash)
  const [queueLoaded, setQueueLoaded] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const slug = window.localStorage.getItem("amphoreus_selected_client");
    if (slug) setClientSlug(slug);
  }, []);

  const loadQueue = useCallback(async () => {
    if (!clientSlug) return;
    try {
      const queue: HertaQueueResponse = await hertaApi.queue(clientSlug);
      const handle = (queue as any).linkedin_username;
      if (handle) setCreator(handle);
      const posts = (queue.posts || []).slice(0, 10);
      if (posts.length > 0) {
        setDrafts(
          posts.map((p, i) => ({ id: `q_${i}_${newDraftId()}`, text: p.post_text || "" })),
        );
        setQueueLoaded(true);
      }
    } catch (exc: any) {
      setError(`Queue load failed: ${exc?.message || exc}`);
    }
  }, [clientSlug]);

  const addDraft = () =>
    setDrafts((d) => [...d, { id: newDraftId(), text: "" }]);
  const removeDraft = (id: string) =>
    setDrafts((d) => (d.length <= 1 ? d : d.filter((x) => x.id !== id)));
  const updateDraft = (id: string, text: string) =>
    setDrafts((d) => d.map((x) => (x.id === id ? { ...x, text } : x)));

  const eligibleDrafts = useMemo(
    () => drafts.filter((d) => d.text.trim().length > 0),
    [drafts],
  );

  const submitRank = useCallback(async () => {
    setError(null);
    setRanking(null);
    setInspections({});
    if (!creator.trim()) {
      setError("Creator handle required (e.g. heather-adkins)");
      return;
    }
    if (eligibleDrafts.length === 0) {
      setError("Paste at least one draft");
      return;
    }
    setRankingBusy(true);
    try {
      const result = await hertaApi.rank({
        creator_username: creator.trim().toLowerCase(),
        posts: eligibleDrafts.map((d) => ({ post_text: d.text.trim() })),
      });
      setRanking(result);
    } catch (exc: any) {
      setError(`Rank failed: ${exc?.message || exc}`);
    } finally {
      setRankingBusy(false);
    }
  }, [creator, eligibleDrafts]);

  const submitInspect = useCallback(
    async (postIndex: number, postText: string) => {
      setInspecting((s) => new Set(s).add(postIndex));
      try {
        const res: HertaInspectResponse = await hertaApi.score({
          creator_username: creator.trim().toLowerCase(),
          posts: [{ post_text: postText }],
        });
        const detail = res.per_post?.[0];
        if (detail) {
          setInspections((m) => ({ ...m, [postIndex]: { ...detail, post_index: postIndex } }));
        }
      } catch (exc: any) {
        setError(`Inspect failed: ${exc?.message || exc}`);
      } finally {
        setInspecting((s) => {
          const next = new Set(s);
          next.delete(postIndex);
          return next;
        });
      }
    },
    [creator],
  );

  return (
    <div className="mx-auto max-w-5xl px-6 py-12">
      <div className="flex items-start justify-between mb-6">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight">Herta</h1>
          <p className="mt-1 text-sm italic text-stone-500">
            Rank candidate drafts against this creator&apos;s own engagement history.
          </p>
        </div>
        <Link href="/home" className="text-sm text-stone-500 hover:text-stone-700">
          ← Home
        </Link>
      </div>

      <div className="rounded-md border border-stone-200 bg-white p-5 shadow-sm">
        <div className="mb-4">
          <label className="block text-xs font-medium uppercase tracking-wide text-stone-500 mb-1">
            Creator handle (LinkedIn slug, e.g. <code>heather-adkins</code>)
          </label>
          <div className="flex gap-2">
            <input
              type="text"
              value={creator}
              onChange={(e) => setCreator(e.target.value)}
              placeholder="creator-username"
              className="flex-1 rounded border border-stone-300 px-3 py-2 text-sm font-mono"
            />
            {clientSlug && !queueLoaded && (
              <button
                onClick={loadQueue}
                className="rounded border border-stone-300 bg-stone-50 px-3 py-2 text-xs font-medium text-stone-700 hover:bg-stone-100"
              >
                Load {clientSlug}&apos;s queue
              </button>
            )}
          </div>
        </div>

        <div className="space-y-3">
          <label className="block text-xs font-medium uppercase tracking-wide text-stone-500">
            Candidate drafts ({eligibleDrafts.length})
          </label>
          {drafts.map((d, i) => (
            <div key={d.id} className="flex gap-2">
              <span className="mt-2 w-6 shrink-0 text-right text-xs font-medium text-stone-400">
                {i + 1}
              </span>
              <textarea
                value={d.text}
                onChange={(e) => updateDraft(d.id, e.target.value)}
                placeholder={`Paste draft ${i + 1}...`}
                rows={4}
                className="flex-1 rounded border border-stone-300 px-3 py-2 text-sm font-mono"
              />
              {drafts.length > 1 && (
                <button
                  onClick={() => removeDraft(d.id)}
                  className="self-start mt-1 text-xs text-stone-400 hover:text-red-500"
                >
                  remove
                </button>
              )}
            </div>
          ))}
          <button
            onClick={addDraft}
            className="text-xs text-stone-500 hover:text-stone-700 underline-offset-2 hover:underline"
          >
            + add another draft
          </button>
        </div>

        <div className="mt-5 flex items-center gap-3">
          <button
            onClick={submitRank}
            disabled={ranking_busy || eligibleDrafts.length === 0 || !creator.trim()}
            className="rounded-md bg-stone-900 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-stone-800 disabled:opacity-50"
          >
            {ranking_busy ? "Ranking..." : `Rank ${eligibleDrafts.length} draft${eligibleDrafts.length === 1 ? "" : "s"}`}
          </button>
          <span className="text-xs text-stone-500">
            Fast path: per-creator centroid score, ~1-3s per draft.
          </span>
        </div>

        {error && (
          <div className="mt-4 rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
            {error}
          </div>
        )}
      </div>

      {ranking && (
        <RankingPanel
          ranking={ranking}
          drafts={eligibleDrafts}
          inspections={inspections}
          inspecting={inspecting}
          onInspect={submitInspect}
        />
      )}
    </div>
  );
}

function RankingPanel({
  ranking,
  drafts,
  inspections,
  inspecting,
  onInspect,
}: {
  ranking: HertaRankResponse;
  drafts: Draft[];
  inspections: Record<number, HertaInspectPerPost>;
  inspecting: Set<number>;
  onInspect: (postIndex: number, postText: string) => void;
}) {
  const orderedPosts = useMemo(() => {
    return ranking.ranking
      .map((idx) => ranking.per_post.find((p) => p.post_index === idx))
      .filter((p): p is HertaRankPerPost => p !== undefined);
  }, [ranking]);

  const refRx = ranking.per_post[0]?.reference_post?.total_reactions ?? 0;
  const refSnippet = ranking.per_post[0]?.reference_post?.post_text || "";

  return (
    <div className="mt-8">
      <h2 className="text-lg font-semibold tracking-tight">Ranking</h2>
      <p className="mt-1 text-xs text-stone-500">
        Sorted by centroid score (descending). Higher = embeds closer to this
        creator&apos;s top-quartile post centroid than to their bottom-quartile.
        {refRx > 0 && (
          <>
            {" "}Reference top post: <span className="font-mono">{refRx} rx</span>
            {refSnippet && (
              <span className="ml-1 italic text-stone-400">
                — {refSnippet.slice(0, 80)}{refSnippet.length > 80 ? "…" : ""}
              </span>
            )}
            .
          </>
        )}
      </p>

      <div className="mt-4 space-y-3">
        {orderedPosts.map((p, rank) => {
          const draft = drafts[p.post_index];
          const inspectionData = inspections[p.post_index];
          const isInspecting = inspecting.has(p.post_index);
          const meta = p.centroid_meta;

          return (
            <div
              key={p.post_index}
              className="rounded-md border border-stone-200 bg-white p-4 shadow-sm"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <span className="text-2xl font-bold text-stone-300">#{rank + 1}</span>
                  <div>
                    <div className={`text-2xl font-mono font-semibold ${scoreColor(p.centroid_score)}`}>
                      {fmtScore(p.centroid_score)}
                    </div>
                    <div className="text-xs text-stone-400">
                      cos_top={meta.cos_top?.toFixed(3) ?? "—"} ·{" "}
                      cos_bot={meta.cos_bot?.toFixed(3) ?? "—"} ·{" "}
                      n_history={meta.n_history_posts}
                    </div>
                  </div>
                </div>
                <div className="text-right">
                  <button
                    onClick={() => onInspect(p.post_index, draft?.text || "")}
                    disabled={isInspecting || !draft}
                    className="rounded border border-stone-300 bg-stone-50 px-3 py-1 text-xs font-medium text-stone-700 hover:bg-stone-100 disabled:opacity-50"
                  >
                    {isInspecting ? "Inspecting (~80s)..." : inspectionData ? "Re-inspect" : "Inspect (slow)"}
                  </button>
                </div>
              </div>

              {meta._error && (
                <div className="mt-3 rounded bg-amber-50 px-3 py-2 text-xs text-amber-700">
                  {meta._error}
                </div>
              )}

              <div className="mt-3 whitespace-pre-wrap rounded bg-stone-50 px-3 py-2 text-sm font-mono text-stone-700">
                {(draft?.text || "").slice(0, 500)}
                {(draft?.text || "").length > 500 && "…"}
              </div>

              {inspectionData && <InspectionDetail detail={inspectionData} />}
            </div>
          );
        })}
      </div>

      <details className="mt-6 text-xs text-stone-500">
        <summary className="cursor-pointer hover:text-stone-700">Methodology</summary>
        <p className="mt-2 leading-relaxed">{ranking.meta?.rationale}</p>
        <p className="mt-2 leading-relaxed">
          <span className="font-semibold">Cross-creator caveat:</span>{" "}
          centroid scores are per-creator. They&apos;re comparable WITHIN a
          creator (rank A vs B for the same author) but NOT across creators
          (a +0.14 for one creator isn&apos;t &quot;better&quot; than a +0.05
          for another — different baselines).
        </p>
      </details>
    </div>
  );
}

function InspectionDetail({ detail }: { detail: HertaInspectPerPost }) {
  return (
    <div className="mt-3 border-t border-stone-100 pt-3 space-y-2 text-xs">
      {detail.needs_review && (
        <div className="rounded bg-amber-50 px-2 py-1 text-amber-800">
          <span className="font-semibold">Slop guard tripped:</span>{" "}
          {detail.slop_signals.join(", ")}
        </div>
      )}
      <div className="grid grid-cols-2 gap-3">
        <div>
          <div className="font-semibold text-stone-600 mb-1">Hook</div>
          <div className="font-mono text-stone-500">
            H_client={detail.hook_features.H_client}, H_bank={detail.hook_features.H_bank},
            shape={detail.hook_features.H_shape_penalty}
          </div>
        </div>
        <div>
          <div className="font-semibold text-stone-600 mb-1">Body</div>
          <div className="font-mono text-stone-500">
            aglaea={detail.body_features.aglaea_score ?? "?"}/10
            {", "}irontomb={detail.body_features.irontomb_gestalt_sentiment ?? "?"}
            {", "}flagged={detail.body_features.aglaea_flagged_count ?? "?"}
          </div>
        </div>
      </div>
    </div>
  );
}
