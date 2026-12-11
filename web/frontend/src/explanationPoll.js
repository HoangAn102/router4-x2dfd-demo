/**
 * V5 option C (EXPLANATION_ASYNC): wait for the background explanation of an image request.
 * Pure (fetch/sleep injected) so it can be tested with node.
 * Returns {status: 'ready'|'failed'|'expired'|'timeout'|'cancelled', explanation, explanation_consistent}.
 */
export async function pollExplanation(requestId, {
  fetchImpl = fetch,
  base = '/gpu-api/api/v1',
  intervalMs = 1500,
  timeoutMs = 180000,
  sleep = (ms) => new Promise((r) => setTimeout(r, ms)),
  isCancelled = () => false,
  onPartial = null,          // V6 streaming: called with the text generated so far (status "streaming")
  streamIntervalMs = 300,
} = {}) {
  const t0 = Date.now();
  for (;;) {
    if (isCancelled()) return { status: 'cancelled' };
    let res;
    try {
      res = await fetchImpl(`${base}/analyze/explanation/${encodeURIComponent(requestId)}`);
    } catch {
      res = null;  // transient network error: retry until timeout
    }
    if (res && res.status === 404) return { status: 'expired' };
    if (res && res.ok) {
      const body = await res.json().catch(() => null);
      if (body && body.status === 'streaming') {
        if (onPartial && typeof body.partial === 'string') onPartial(body.partial);
        if (Date.now() - t0 > timeoutMs) return { status: 'timeout' };
        await sleep(streamIntervalMs);
        continue;
      }
      if (body && body.status !== 'pending') return body;
    }
    if (Date.now() - t0 > timeoutMs) return { status: 'timeout' };
    await sleep(intervalMs);
  }
}
