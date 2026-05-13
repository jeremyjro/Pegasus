"use client";

/**
 * Landing / sign-in page.
 *
 * Two states:
 *  1. User already has a valid Supabase session → redirect straight to /home.
 *  2. No session → show "Sign in with Google" button which kicks off the
 *     Supabase OAuth flow. Google → Supabase callback → our
 *     /auth/callback handler → /home.
 *
 * This page is the ONLY unauthenticated surface; apiFetch's 401 handler
 * (``src/lib/api.ts``) sends unauthorized requests back here, so it has
 * to render without ever calling the backend.
 */

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { getSession, signInWithGoogle } from "@/lib/supabase";

export default function Home() {
  const router = useRouter();
  const [signingIn, setSigningIn] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // If the user lands here but already has a session (e.g. they bookmarked
  // the root URL or came back in a new tab), skip the button and bounce
  // them to the app.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const session = await getSession();
        if (!cancelled && session?.access_token) {
          // Keep api.ts's localStorage cache in sync with the live session
          // — the /auth/callback handler already does this on first sign-in,
          // but we re-mirror on every return visit for robustness.
          localStorage.setItem("access_token", session.access_token);
          router.replace("/home");
        }
      } catch {
        // Fall through to the sign-in button.
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [router]);

  const handleSignIn = async () => {
    if (signingIn) return;
    setSigningIn(true);
    setError(null);
    const { error: err } = await signInWithGoogle();
    if (err) {
      setError(err.message || "Sign-in failed");
      setSigningIn(false);
    }
    // On success, Supabase navigates the browser to Google. No code runs
    // after this point until /auth/callback resumes on return.
  };

  return (
    <div className="flex min-h-screen items-center justify-center px-6">
      <div className="w-full max-w-md space-y-8 rounded-2xl bg-white p-10 shadow-sm">
        <div className="text-center">
          <h1 className="text-4xl font-semibold tracking-tight text-stone-900">Cyrene</h1>
          <p className="mt-3 text-sm italic text-stone-400">
            This will be a LinkedIn journey like none that has come before.
          </p>
        </div>

        <button
          onClick={handleSignIn}
          disabled={signingIn}
          className="w-full rounded-lg bg-stone-900 px-4 py-3 text-sm font-medium text-white transition-colors hover:bg-stone-800 disabled:opacity-50"
        >
          {signingIn ? "Redirecting to Google…" : "Sign in with Google"}
        </button>

        {error && (
          <p className="text-center text-xs text-red-600">{error}</p>
        )}
      </div>
    </div>
  );
}
