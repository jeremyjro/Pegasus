/**
 * PCM16 AudioWorklet for Tribbie browser capture.
 *
 * Sits at the end of the WebAudio graph after a MediaStreamAudioSourceNode
 * (from the getUserMedia mic stream) and another one (from the
 * getDisplayMedia tab-audio stream) have been mixed into a single mono
 * channel. This processor takes each 128-sample AudioWorklet block,
 * clamps the float32 samples to [-1, 1], converts to little-endian
 * Int16, and posts the raw ArrayBuffer back to the main thread.
 *
 * Main-thread code hands every posted buffer to the /api/interview/audio/
 * {job_id} WebSocket. Backend (tribbie.py) feeds the frames into the
 * active Deepgram connection (primary) or the Whisper silence-detection
 * buffer (fallback) — both already expect Int16 PCM 16 kHz mono.
 *
 * The AudioContext is instantiated with sampleRate: 16000 so this
 * worklet receives samples already at Tribbie's target rate — no
 * server-side resampling needed, smallest possible wire size.
 *
 * Reference: https://developer.mozilla.org/docs/Web/API/AudioWorkletProcessor
 */
class PCM16Worklet extends AudioWorkletProcessor {
  process(inputs) {
    // inputs is [channel_count][block_size] float32 samples. First input
    // is the connected upstream node. Empty on the very first call
    // before upstream routing stabilizes — bail cleanly.
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const channel = input[0];
    if (!channel || channel.length === 0) return true;

    // Convert float32 [-1, 1] → Int16 little-endian.
    const out = new Int16Array(channel.length);
    for (let i = 0; i < channel.length; i++) {
      const s = Math.max(-1, Math.min(1, channel[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    // Transfer the underlying buffer so we don't pay copy cost per frame.
    this.port.postMessage(out.buffer, [out.buffer]);
    return true;
  }
}

registerProcessor("pcm16-worklet", PCM16Worklet);
