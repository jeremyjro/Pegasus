"use client";

/**
 * Cyrene home page — client picker + three workflow boxes.
 *
 * Layout:
 *   1. Ghostwriter (Stelle)       → /ghostwriter/{slug}
 *   2. Interview Prep (Aglaea+Tribbie) → /interview/{slug}
 *   3. Transcripts (file mgmt)    → /transcripts/{slug}
 *
 * The dropdown is populated from /api/clients, which is already ACL-scoped
 * by the backend — admins see everything, scoped users only see the clients
 * they've been granted access to.
 */

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

import { clientsApi, deployApi } from "@/lib/api";
import { useMe } from "@/lib/auth-context";

export default function HomePage() {
  const { me } = useMe();
  const isAdmin = me?.is_admin ?? false;
  // Push-Code-to-Fly must only show when the browser is literally on
  // localhost — never trust the backend's ``auth_enabled`` signal here,
  // because during auth-migration windows the backend may briefly report
  // "auth disabled" (e.g. no verifier configured) which would expose the
  // deploy button to anyone who browsed to the public domain.
  const isLocal =
    typeof window !== "undefined" &&
    (window.location.hostname === "localhost" ||
      window.location.hostname === "127.0.0.1");
  const [company, setCompanyRaw] = useState("");
  const [clientList, setClientList] = useState<string[]>([]);
  const [loadingClients, setLoadingClients] = useState(true);

  // Deploy state
  const [deploying, setDeploying] = useState<string | null>(null); // "code" | "data" | null
  const [deployLog, setDeployLog] = useState("");

  const pollDeploy = useCallback(async (key: string, label: string) => {
    setDeploying(label);
    setDeployLog("Starting...");
    const poll = async () => {
      for (let i = 0; i < 120; i++) {
        await new Promise((r) => setTimeout(r, 3000));
        try {
          const s = await deployApi.status(key);
          if (s.status === "completed") {
            setDeployLog(`✓ ${label} succeeded.`);
            setDeploying(null);
            return;
          }
          if (s.status === "failed") {
            setDeployLog(`✗ ${label} failed:\n${s.log?.slice(-500) || "unknown error"}`);
            setDeploying(null);
            return;
          }
          setDeployLog(`Running... (${(i + 1) * 3}s)`);
        } catch {
          // keep polling
        }
      }
      setDeployLog("Timed out waiting for deploy.");
      setDeploying(null);
    };
    poll();
  }, []);

  async function handleDeployCode() {
    if (deploying) return;
    try {
      const res = await deployApi.code("both");
      if (res.status === "already_running") {
        setDeployLog("A deploy is already running.");
        return;
      }
      pollDeploy(res.key, "Code deploy");
    } catch (e) {
      setDeployLog(`Error: ${e}`);
    }
  }

  // Persist selected client across navigation
  function setCompany(value: string) {
    setCompanyRaw(value);
    if (value) {
      localStorage.setItem("amphoreus_selected_client", value);
    }
  }

  useEffect(() => {
    // Restore last selected client
    const saved = localStorage.getItem("amphoreus_selected_client");
    if (saved) setCompanyRaw(saved);

    clientsApi
      .list()
      .then((data) => setClientList(data.clients.map((c) => c.slug)))
      .catch(() => {})
      .finally(() => setLoadingClients(false));
  }, []);

  const slug = company.trim().toLowerCase().replace(/\s+/g, "-");
  const hasCompany = slug.length > 0;

  const workflows = [
    {
      title: "Stelle",
      href: `/ghostwriter/${slug}`,
      description:
        "Generate a batch of LinkedIn posts. Stelle reads transcripts, mines them for angles, drafts against Irontomb, and iterates until each post clears the adversarial bar.",
    },
    {
      title: "Cyrene",
      href: `/interview/${slug}`,
      description:
        "Strategic review + interview prep. Cyrene studies engagement trajectories, ICP exposure trends, warm prospects, and produces a data-backed brief: what to ask in the next interview, who to DM, what Stelle should prioritize.",
    },
    {
      title: "Herta",
      href: `/herta`,
      description:
        "Rank candidate drafts against the client's own engagement history. Per-creator embedding centroid scorer — answers \"is this draft closer to MY high-engagement posts than to MY low-engagement ones?\". Inspect path also surfaces Irontomb anchor reactions + Aglaea voice flags for slop review.",
    },
    {
      title: "Transcripts",
      href: `/transcripts/${slug}`,
      description:
        "Upload files or paste text into the client's context. Everything Stelle reads lives here.",
    },
  ];

  return (
    <div className="mx-auto max-w-5xl px-6 py-16">
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-4xl font-semibold tracking-tight">Cyrene</h1>
          <p className="mt-2 text-sm italic text-stone-400">
            This will be a LinkedIn journey like none that has come before.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {isLocal && (
            <button
              onClick={handleDeployCode}
              disabled={!!deploying}
              className="rounded-md border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-medium text-blue-700 shadow-sm transition-colors hover:bg-blue-100 disabled:opacity-50"
            >
              {deploying === "Code deploy" ? "Deploying..." : "Push Code → Fly"}
            </button>
          )}
          {isAdmin && (
            <Link
              href="/usage"
              className="rounded-md border border-stone-200 bg-white px-3 py-1.5 text-xs font-medium text-stone-600 shadow-sm transition-colors hover:border-stone-300 hover:text-stone-900"
            >
              Usage →
            </Link>
          )}
        </div>
      </div>

      {deployLog && (
        <div className="mt-4 rounded-lg border border-stone-200 bg-stone-900 px-4 py-3 text-xs font-mono text-stone-300 whitespace-pre-wrap">
          {deployLog}
          {!deploying && (
            <button
              onClick={() => setDeployLog("")}
              className="ml-3 text-stone-500 hover:text-stone-300"
            >
              ✕
            </button>
          )}
        </div>
      )}

      <div className="mt-10 flex items-end gap-4">
        <div className="flex-1">
          <label htmlFor="company" className="block text-sm font-medium text-stone-700">
            Client
          </label>
          <select
            id="company"
            value={company}
            onChange={(e) => setCompany(e.target.value)}
            className="mt-1 w-full rounded-lg border border-stone-300 bg-white px-3 py-2 text-sm shadow-sm focus:border-stone-500 focus:outline-none focus:ring-1 focus:ring-stone-500"
          >
            <option value="">
              {loadingClients ? "Loading clients…" : "Select a client"}
            </option>
            {clientList.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
        <p className="pb-2 text-xs text-stone-400">
          Maps to <code className="rounded bg-stone-100 px-1">memory/{slug || "…"}/</code>
        </p>
      </div>

      <div className="mt-10 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
        {workflows.map((w) =>
          hasCompany ? (
            <Link
              key={w.title}
              href={w.href}
              className="group rounded-xl border border-stone-200 bg-white p-6 shadow-sm transition-all hover:border-stone-300 hover:shadow-md"
            >
              <h2 className="text-lg font-medium text-stone-900 group-hover:text-stone-700">
                {w.title}
              </h2>
              <p className="mt-1 text-sm text-stone-500">{w.description}</p>
            </Link>
          ) : (
            <div
              key={w.title}
              title="Select a client above first"
              className="cursor-not-allowed rounded-xl border border-stone-200 bg-stone-50 p-6 opacity-40"
            >
              <h2 className="text-lg font-medium text-stone-400">{w.title}</h2>
              <p className="mt-1 text-sm text-stone-400">{w.description}</p>
            </div>
          )
        )}
      </div>

    </div>
  );
}
