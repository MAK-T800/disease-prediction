/**
 * Lightweight zero-dependency Vercel catch-all proxy for /api/* -> Render / Railway Flask backend.
 * Configure BACKEND_URL in Vercel Project Settings -> Environment Variables
 * (e.g., https://medpredict-api.onrender.com or https://medpredict-api.up.railway.app).
 */

const ALLOWED_METHODS = new Set(["GET", "POST", "OPTIONS"]);
const DEFAULT_BACKEND_URL = "https://medpredict-api-jtvh.onrender.com";

function normalizeBackendBase(raw) {
  if (!raw || typeof raw !== "string") return null;
  const trimmed = raw.trim().replace(/\/+$/, "");
  if (!/^https?:\/\/[^/\s]+/i.test(trimmed)) return null;
  return trimmed;
}

async function readRequestBody(req) {
  if (req.method === "GET" || req.method === "HEAD" || req.method === "OPTIONS") {
    return undefined;
  }
  if (Buffer.isBuffer(req.body)) return req.body;
  if (typeof req.body === "string") return req.body;
  if (req.body && typeof req.body === "object") return JSON.stringify(req.body);

  const chunks = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  return chunks.length ? Buffer.concat(chunks) : undefined;
}

module.exports = async function handler(req, res) {
  if (!ALLOWED_METHODS.has(req.method)) {
    res.status(405).json({ error: "Method not allowed", message: "Method not allowed" });
    return;
  }

  if (req.method === "OPTIONS") {
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");
    res.status(204).end();
    return;
  }

  const rawBackend =
    process.env.BACKEND_URL === undefined ? DEFAULT_BACKEND_URL : process.env.BACKEND_URL;
  const backendBase = normalizeBackendBase(rawBackend);
  if (!backendBase) {
    res.status(503).json({
      error: "BACKEND_URL environment variable is not configured in Vercel Project Settings.",
      message:
        "Backend API not configured. Set BACKEND_URL in Vercel Project Settings to your Render or Railway Flask URL (e.g., https://medpredict-api.onrender.com).",
    });
    return;
  }

  // Reject raw or percent-encoded path traversal before URL normalization.
  const rawUrl = String(req.url || "/api/health");
  const rawPath = rawUrl.split("?")[0];
  let decodedRawPath = rawPath;
  try {
    decodedRawPath = decodeURIComponent(rawPath);
  } catch {
    res.status(400).json({ error: "Invalid API path", message: "Invalid API path" });
    return;
  }
  if (rawPath.includes("..") || decodedRawPath.includes("..")) {
    res.status(400).json({ error: "Invalid API path", message: "Invalid API path" });
    return;
  }

  // Reconstruct the exact /api/... path and preserve any query parameters.
  const incomingUrl = new URL(rawUrl, "http://localhost");
  let apiPath = incomingUrl.pathname;
  if (!apiPath.startsWith("/api/")) {
    const segs = Array.isArray(req.query?.path)
      ? req.query.path.join("/")
      : String(req.query?.path || "");
    if (segs.includes("..")) {
      res.status(400).json({ error: "Invalid API path", message: "Invalid API path" });
      return;
    }
    apiPath = "/api/" + segs.replace(/^\/+/, "");
  }

  if (!apiPath.startsWith("/api/") || apiPath.includes("..")) {
    res.status(400).json({ error: "Invalid API path", message: "Invalid API path" });
    return;
  }

  const targetUrl = backendBase + apiPath + incomingUrl.search;

  const forwardHeaders = { Accept: req.headers["accept"] || "*/*" };
  if (req.headers["content-type"]) {
    forwardHeaders["Content-Type"] = req.headers["content-type"];
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 55000);

  try {
    const body = await readRequestBody(req);
    const upstream = await fetch(targetUrl, {
      method: req.method,
      headers: forwardHeaders,
      body,
      redirect: "manual",
      signal: controller.signal,
    });

    clearTimeout(timeoutId);

    const contentType = upstream.headers.get("content-type");
    const contentDisp = upstream.headers.get("content-disposition");
    const cacheControl = upstream.headers.get("cache-control");

    if (contentType) res.setHeader("Content-Type", contentType);
    if (contentDisp) res.setHeader("Content-Disposition", contentDisp);
    res.setHeader("Cache-Control", cacheControl || "no-store");

    const buf = Buffer.from(await upstream.arrayBuffer());
    res.status(upstream.status).send(buf);
  } catch (err) {
    clearTimeout(timeoutId);
    const isTimeout = err && err.name === "AbortError";
    res.status(isTimeout ? 504 : 502).json({
      error: isTimeout
        ? "Backend API timed out (Render free tier may still be waking up). Please retry in a few seconds."
        : "Unable to reach the Flask backend API.",
      message: isTimeout
        ? "Backend API is waking up — please retry in a few seconds."
        : "Unable to reach backend API. Verify BACKEND_URL and check that your Render/Railway service is running.",
    });
  }
};
