/**
 * Browser-side audio capture for Tribbie interviews.
 *
 * Flow:
 *   1. getUserMedia({ audio }) — microphone
 *   2. getDisplayMedia({ video, audio }) — share the call tab; user must
 *      check "Share tab audio" in the Chrome picker. We discard the video
 *      track immediately (we only need the audio). Without a tab-audio
 *      stream the interviewee's voice never reaches the backend — we
 *      throw a clear error so the UI can prompt a retry.
 *   3. AudioContext({ sampleRate: 16000 }) — resamples both streams down
 *      to Tribbie's target rate via the browser's high-quality resampler.
 *   4. Mix mic + tab audio through two GainNodes into a single mono
 *      MediaStreamDestination → PCM16 AudioWorklet.
 *   5. Worklet posts Int16 ArrayBuffers; we forward each one over a
 *      WebSocket to /api/interview/audio/{jobId}.
 *
 * No install, no BlackHole, no local backend. Works from cyrene.fly.dev
 * on any modern Chrome/Edge. Safari's getDisplayMedia audio support is
 * still partial, so we feature-detect and surface a clear error if the
 * user tries to start a session on Safari.
 */

import { API_BASE } from "./api";

export interface CaptureHandle {
  stop: () => Promise<void>;
  /** True once the WS handshake + first-frame has round-tripped. */
  ready: Promise<void>;
  /** Resolves with the first backend-side error that closes the WS. */
  onError: (cb: (err: Error) => void) => void;
}

export interface CaptureOptions {
  /**
   * Capture the interviewer's microphone too (default: true).
   *
   * When true we request getUserMedia alongside getDisplayMedia and
   * mix both into the single mono stream uploaded to the backend.
   * Transcript includes both sides of the conversation but your mic
   * may pick up the remote voice if you're on speakers — use
   * headphones to avoid bleed.
   *
   * When false we skip getUserMedia entirely. Transcript is
   * interviewee-only (same scope as the legacy BlackHole path). No
   * bleed possible because the mic is never in the pipeline.
   */
  captureMic?: boolean;
}

/** Convert an https://cyrene.fly.dev API_BASE to wss:// for the WS URL. */
function wsUrlFor(path: string): string {
  // API_BASE is "" in prod (same-origin) or "http://localhost:8000" in dev.
  if (!API_BASE) {
    // Same-origin. Build from window.location.
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${scheme}//${window.location.host}${path}`;
  }
  const asUrl = new URL(API_BASE);
  const scheme = asUrl.protocol === "https:" ? "wss:" : "ws:";
  return `${scheme}//${asUrl.host}${path}`;
}

function isGetDisplayMediaSupported(): boolean {
  return (
    typeof navigator !== "undefined"
    && !!navigator.mediaDevices
    && typeof navigator.mediaDevices.getDisplayMedia === "function"
  );
}

/**
 * Start a browser-capture session bound to ``jobId``.
 *
 * Must be called from a user-gesture handler (click) — getDisplayMedia
 * requires that, and so does the AudioContext for autoplay policy.
 *
 * Throws synchronously on feature-detect failure (Safari etc.) and
 * rejects the returned promise on any mid-setup failure (user denied
 * share, no tab audio, WS refused). Caller catches + surfaces.
 */
export async function startInterviewCapture(
  jobId: string,
  opts: CaptureOptions = {},
): Promise<CaptureHandle> {
  const captureMic = opts.captureMic ?? true;

  if (!isGetDisplayMediaSupported()) {
    throw new Error(
      "Your browser doesn't support screen audio capture (getDisplayMedia). "
        + "Use Chrome or Edge on desktop. Safari audio capture support is still partial."
    );
  }

  // 1. Microphone (optional) ---------------------------------------------
  // echoCancellation: the browser's AEC expects the remote stream to be
  // played back through the default output — but we're also mixing that
  // remote stream in via getDisplayMedia. AEC on the mic would partially
  // cancel the remote voice from the mic track. We turn it off and rely
  // on spatial separation (headphones) to keep the interviewer's mic
  // clean of remote bleed. When captureMic is false we skip this step
  // entirely — transcript becomes interviewee-only, zero bleed risk.
  let micStream: MediaStream | null = null;
  if (captureMic) {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  }

  // 2. Tab/window audio via getDisplayMedia ------------------------------
  // The Chrome picker shows the user a list of tabs/windows with an
  // "Also share tab audio" checkbox. If they don't check it we get a
  // video-only stream — useless for Tribbie, error out with a clear msg.
  let displayStream: MediaStream;
  try {
    displayStream = await navigator.mediaDevices.getDisplayMedia({
      video: true, // getDisplayMedia requires at least one of video/audio
      audio: true,
    });
  } catch (err) {
    micStream?.getTracks().forEach((t) => t.stop());
    throw new Error(
      `Screen-share permission denied or cancelled: ${(err as Error).message}`
    );
  }

  const tabAudioTracks = displayStream.getAudioTracks();
  if (tabAudioTracks.length === 0) {
    micStream?.getTracks().forEach((t) => t.stop());
    displayStream.getTracks().forEach((t) => t.stop());
    throw new Error(
      "No tab audio shared. When you pick the Zoom/Meet/Slack call tab, "
        + "make sure the 'Share tab audio' checkbox is checked in the picker."
    );
  }

  // Discard the video track immediately — we only need audio, and
  // leaving the video track active wastes resources and shows the
  // pulsing red share indicator for longer than necessary.
  displayStream.getVideoTracks().forEach((t) => t.stop());

  // 3. AudioContext @ 16 kHz ---------------------------------------------
  // The browser resamples both source streams to 16 kHz for us via its
  // high-quality AudioWorklet pipeline. No server-side resampling, no
  // accidentally-sending-48kHz-and-breaking-Deepgram.
  const ctx = new AudioContext({ sampleRate: 16_000 });
  // Worklet module lives at /public/pcm-worklet.js (top-level relative
  // URL so dev + prod both serve it from the static root).
  await ctx.audioWorklet.addModule("/pcm-worklet.js");

  const tabSource = ctx.createMediaStreamSource(
    new MediaStream(tabAudioTracks)
  );

  // 4. Mix into a single mono path ---------------------------------------
  // Equal-weighted simple sum. No AGC on the mix — Tribbie's downstream
  // (Deepgram diarization / Whisper VAD) handles dynamic range fine.
  // If captureMic is off we connect only tabSource; transcript becomes
  // interviewee-only (matches the legacy BlackHole scope).
  const mixer = ctx.createGain();
  mixer.gain.value = 1.0;
  tabSource.connect(mixer);
  if (micStream) {
    const micSource = ctx.createMediaStreamSource(micStream);
    micSource.connect(mixer);
  }

  const worklet = new AudioWorkletNode(ctx, "pcm16-worklet", {
    numberOfInputs: 1,
    numberOfOutputs: 0,
    channelCount: 1,
    channelCountMode: "explicit",
    channelInterpretation: "speakers",
  });
  mixer.connect(worklet);

  // 5. WebSocket ---------------------------------------------------------
  const ws = new WebSocket(wsUrlFor(`/api/interview/audio/${jobId}`));
  ws.binaryType = "arraybuffer";

  let errorCb: (err: Error) => void = () => {};
  const readyPromise = new Promise<void>((resolve, reject) => {
    const openTimeout = window.setTimeout(() => {
      reject(new Error("Audio WebSocket didn't open within 10s"));
    }, 10_000);
    ws.addEventListener("open", () => {
      window.clearTimeout(openTimeout);
      resolve();
    });
    ws.addEventListener("error", (ev) => {
      window.clearTimeout(openTimeout);
      const err = new Error("Audio WebSocket error");
      errorCb(err);
      reject(err);
    });
  });

  ws.addEventListener("close", (ev) => {
    if (!ev.wasClean) {
      errorCb(new Error(`Audio WebSocket closed (code=${ev.code})`));
    }
  });

  // Start forwarding frames once the WS is open.
  await readyPromise;
  worklet.port.onmessage = (ev: MessageEvent<ArrayBuffer>) => {
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(ev.data);
    }
  };

  const stop = async () => {
    try {
      worklet.port.onmessage = null;
      worklet.disconnect();
    } catch {/* already disconnected */}
    try {
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close(1000, "session stopped");
      }
    } catch {/* already closed */}
    try {
      await ctx.close();
    } catch {/* already closed */}
    micStream?.getTracks().forEach((t) => t.stop());
    displayStream.getTracks().forEach((t) => t.stop());
  };

  return {
    stop,
    ready: readyPromise,
    onError: (cb) => { errorCb = cb; },
  };
}
