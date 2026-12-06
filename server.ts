import express from "express";
import path from "path";
import crypto from "crypto";
import { GoogleGenAI } from "@google/genai";
import "dotenv/config";

const EPHEMERAL_FALLBACK_SECRET = crypto.randomBytes(32);

function stripHttpOptions(val: any): any {
  if (!val || typeof val !== "object") return val;
  if (Array.isArray(val)) return val.map(stripHttpOptions);
  const out: Record<string, any> = {};
  for (const [k, v] of Object.entries(val)) {
    if (
      k === "httpOptions" ||
      k === "http_options" ||
      k === "abortSignal" ||
      k === "abort_signal" ||
      k === "__proto__" ||
      k === "constructor" ||
      k === "prototype" ||
      k === "cachedContent" ||
      k === "cached_content" ||
      k === "fileSearch" ||
      k === "file_search" ||
      k === "fileSearchStoreNames" ||
      k === "file_search_store_names" ||
      k === "corpora" ||
      k === "semanticRetriever" ||
      k === "semantic_retriever" ||
      k === "previous_interaction_id" ||
      k === "previousInteractionId" ||
      k === "environment" ||
      k === "environment_id" ||
      k === "environmentId" ||
      k === "safetySettings" ||
      k === "safety_settings" ||
      k === "fileData" ||
      k === "file_data"
    ) {
      continue;
    }
    out[k] = stripHttpOptions(v);
  }
  return out;
}

const EXACT_SHOWCASE_HOST_RE =
  /^(?:[a-z0-9-]+-853813963450|ais-(?:dev|pre)-[a-z0-9-]+-73428471351)\.[a-z0-9-]+\.run\.app$/;

function isCloudRunRuntime(): boolean {
  return typeof process.env.K_SERVICE === "string" && process.env.K_SERVICE.trim().length > 0;
}

function getConfiguredAppHostname(): string {
  const raw = (process.env.APP_URL || "").trim();
  if (!raw) return "";
  try {
    return new URL(raw).hostname.toLowerCase();
  } catch {
    return "";
  }
}

function isAllowedOriginUrl(rawUrl: string, inCloudRun: boolean): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (inCloudRun && parsed.protocol !== "https:") return false;
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return false;
    const hostname = parsed.hostname.toLowerCase();
    const configuredHost = getConfiguredAppHostname();
    if (configuredHost && hostname === configuredHost) {
      return true;
    }
    if (
      !inCloudRun &&
      (hostname === "localhost" ||
        hostname === "127.0.0.1" ||
        hostname.endsWith(".usercontent.goog"))
    ) {
      return true;
    }
    return (
      hostname === "aistudio.google.com" ||
      hostname === "ai.studio" ||
      hostname.endsWith(".ai.studio") ||
      EXACT_SHOWCASE_HOST_RE.test(hostname)
    );
  } catch {
    return false;
  }
}

function isAllowedRequestOrigin(req: express.Request): boolean {
  const secFetchSite = String(req.headers["sec-fetch-site"] || "").toLowerCase();
  if (secFetchSite === "cross-site") {
    return false;
  }
  const rawOrigin = req.headers.origin;
  const origin = typeof rawOrigin === "string" ? rawOrigin.trim() : "";
  const inCloudRun = isCloudRunRuntime();

  if (!origin) {
    if (secFetchSite === "same-origin") {
      return true;
    }
    if (req.method === "GET") {
      const referer = typeof req.headers.referer === "string" ? req.headers.referer.trim() : "";
      if (referer) {
        return isAllowedOriginUrl(referer, inCloudRun);
      }
    }
    return false;
  }
  if (origin === "null") return false;
  return isAllowedOriginUrl(origin, inCloudRun);
}

function isInternalOrLoopbackIp(ip: string): boolean {
  const clean = ip.toLowerCase().startsWith("::ffff:") ? ip.slice(7) : ip.toLowerCase();
  if (
    clean === "127.0.0.1" ||
    clean === "::1" ||
    clean.startsWith("127.") ||
    clean.startsWith("10.") ||
    clean.startsWith("169.254.") ||
    clean.startsWith("192.168.") ||
    clean.startsWith("fe80:") ||
    clean.startsWith("fc") ||
    clean.startsWith("fd")
  ) {
    return true;
  }
  const m172 = /^172\.(\d{1,3})\./.exec(clean);
  if (m172) {
    const second = Number(m172[1]);
    if (second >= 16 && second <= 31) return true;
  }
  return false;
}

function getClientIpKey(req: express.Request): string {
  const rawXff = req.headers["x-forwarded-for"];
  const xffStr = Array.isArray(rawXff)
    ? rawXff.join(",")
    : typeof rawXff === "string"
      ? rawXff
      : "";
  if (xffStr) {
    const hops = xffStr
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    while (hops.length > 1 && isInternalOrLoopbackIp(hops[hops.length - 1])) {
      hops.pop();
    }
    if (hops.length > 0 && isCloudRunRuntime()) {
      return `ip:${hops[hops.length - 1].toLowerCase()}`;
    }
  }
  return `ip:${(req.ip || req.socket?.remoteAddress || "unknown").toLowerCase()}`;
}

function requireClientKey(req: express.Request): string | null {
  const raw = req?.headers?.["x-client-id"];
  if (typeof raw === "string" && /^[a-zA-Z0-9._-]{8,128}$/.test(raw.trim())) {
    return `cid:${raw.trim()}`;
  }
  return null;
}

interface RateBucket {
  timestamps: number[];
  active: number;
}

interface MultiRateLimits {
  ipMaxConcurrent: number;
  ipMaxPerMinute: number;
  clientMaxConcurrent: number;
  clientMaxPerMinute: number;
  globalMaxConcurrent: number;
  globalMaxPerMinute: number;
}

const MAX_RATE_BUCKETS = 4096;
const rateBuckets = new Map<string, RateBucket>();

function pruneIdleRateBuckets(cutoff: number): void {
  for (const [k, b] of rateBuckets.entries()) {
    while (b.timestamps.length > 0 && b.timestamps[0] <= cutoff) {
      b.timestamps.shift();
    }
    if (b.active === 0 && b.timestamps.length === 0) {
      rateBuckets.delete(k);
    }
  }
}

function tryAcquireSingleBucket(
  key: string,
  now: number,
  cutoff: number,
  maxConcurrent: number,
  maxPerMinute: number
): (() => void) | null {
  let bucket = rateBuckets.get(key);
  if (bucket) {
    rateBuckets.delete(key);
    rateBuckets.set(key, bucket);
  } else {
    if (rateBuckets.size >= MAX_RATE_BUCKETS) {
      pruneIdleRateBuckets(cutoff);
    }
    if (rateBuckets.size >= MAX_RATE_BUCKETS) {
      const oldest = rateBuckets.keys().next().value;
      if (oldest !== undefined) rateBuckets.delete(oldest);
    }
    bucket = { timestamps: [], active: 0 };
    rateBuckets.set(key, bucket);
  }
  while (bucket.timestamps.length > 0 && bucket.timestamps[0] <= cutoff) {
    bucket.timestamps.shift();
  }
  if (bucket.active >= maxConcurrent || bucket.timestamps.length >= maxPerMinute) {
    return null;
  }
  bucket.timestamps.push(now);
  bucket.active += 1;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    bucket!.active = Math.max(0, bucket!.active - 1);
  };
}

function acquireMultiRateSlot(
  scope: string,
  ipKey: string,
  clientKey: string | null,
  limits: MultiRateLimits
): (() => void) | null {
  const now = Date.now();
  const cutoff = now - 60_000;
  const releasers: Array<() => void> = [];

  const globalRelease = tryAcquireSingleBucket(
    `${scope}:global`,
    now,
    cutoff,
    limits.globalMaxConcurrent,
    limits.globalMaxPerMinute
  );
  if (!globalRelease) return null;
  releasers.push(globalRelease);

  const ipRelease = tryAcquireSingleBucket(
    `${scope}:${ipKey}`,
    now,
    cutoff,
    limits.ipMaxConcurrent,
    limits.ipMaxPerMinute
  );
  if (!ipRelease) {
    globalRelease();
    const gBucket = rateBuckets.get(`${scope}:global`);
    if (gBucket && gBucket.timestamps.length > 0) gBucket.timestamps.pop();
    return null;
  }
  releasers.push(ipRelease);

  if (clientKey) {
    const clientRelease = tryAcquireSingleBucket(
      `${scope}:${clientKey}`,
      now,
      cutoff,
      limits.clientMaxConcurrent,
      limits.clientMaxPerMinute
    );
    if (!clientRelease) {
      ipRelease();
      globalRelease();
      const ipBucket = rateBuckets.get(`${scope}:${ipKey}`);
      if (ipBucket && ipBucket.timestamps.length > 0) ipBucket.timestamps.pop();
      const gBucket = rateBuckets.get(`${scope}:global`);
      if (gBucket && gBucket.timestamps.length > 0) gBucket.timestamps.pop();
      return null;
    }
    releasers.push(clientRelease);
  }

  let allReleased = false;
  return () => {
    if (allReleased) return;
    allReleased = true;
    for (const fn of releasers) fn();
  };
}

function detectImageMimeFromBuffer(buf: Buffer): string | null {
  if (
    buf.length >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47
  ) {
    return "image/png";
  }
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return "image/jpeg";
  }
  if (
    buf.length >= 12 &&
    buf.subarray(0, 4).toString("ascii") === "RIFF" &&
    buf.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    return "image/webp";
  }
  return null;
}

const MAX_INLINE_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_INLINE_IMAGE_BASE64_CHARS = Math.ceil((MAX_INLINE_IMAGE_BYTES * 4) / 3) + 128;
const DATA_IMAGE_RE = /^data:(image\/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=\s]+)$/i;
const BASE64_ONLY_RE = /^[A-Za-z0-9+/=\s]+$/;

function parseValidatedBase64Image(
  rawBytes: unknown,
  rawMime?: unknown
): { mimeType: string; data: string } | null {
  if (
    typeof rawBytes !== "string" ||
    !rawBytes.trim() ||
    rawBytes.length > MAX_INLINE_IMAGE_BASE64_CHARS ||
    !BASE64_ONLY_RE.test(rawBytes)
  ) {
    return null;
  }
  const cleaned = rawBytes.replace(/\s+/g, "");
  const buf = Buffer.from(cleaned, "base64");
  if (buf.length <= 0 || buf.length > MAX_INLINE_IMAGE_BYTES) {
    return null;
  }
  const detectedMime = detectImageMimeFromBuffer(buf);
  if (!detectedMime) return null;
  if (typeof rawMime === "string" && rawMime.trim()) {
    const norm = rawMime.trim().toLowerCase();
    if (
      norm !== "image/jpeg" &&
      norm !== "image/jpg" &&
      norm !== "image/png" &&
      norm !== "image/webp"
    ) {
      return null;
    }
  }
  return { mimeType: detectedMime, data: cleaned };
}

function parseValidatedDataImage(raw: unknown): { mimeType: string; data: string } | null {
  if (typeof raw !== "string" || !raw || raw.length > MAX_INLINE_IMAGE_BASE64_CHARS + 64) {
    return null;
  }
  const match = DATA_IMAGE_RE.exec(raw.trim());
  if (!match) return null;
  return parseValidatedBase64Image(match[2], match[1]);
}


const MAX_SINGLE_MEDIA_BYTES = 16 * 1024 * 1024;
const MAX_TOTAL_MEDIA_BYTES = 18 * 1024 * 1024;
const MAX_SINGLE_MEDIA_BASE64_CHARS = Math.ceil((MAX_SINGLE_MEDIA_BYTES * 4) / 3) + 128;

interface ValidatedMediaItem {
  kind: "image" | "video";
  mimeType: string;
  data: string;
  byteLength: number;
}

function detectVideoMimeFromBuffer(buf: Buffer): string | null {
  if (buf.length >= 12 && buf.subarray(4, 8).toString("ascii") === "ftyp") {
    return "video/mp4";
  }
  if (
    buf.length >= 4 &&
    buf[0] === 0x1a &&
    buf[1] === 0x45 &&
    buf[2] === 0xdf &&
    buf[3] === 0xa3
  ) {
    return "video/webm";
  }
  return null;
}

function parseValidatedMediaItem(rawData: unknown, rawMime: unknown): ValidatedMediaItem | null {
  if (
    typeof rawData !== "string" ||
    !rawData.trim() ||
    rawData.length > MAX_SINGLE_MEDIA_BASE64_CHARS ||
    !BASE64_ONLY_RE.test(rawData)
  ) {
    return null;
  }
  const cleaned = rawData.replace(/\s+/g, "");
  const buf = Buffer.from(cleaned, "base64");
  if (buf.length <= 0 || buf.length > MAX_SINGLE_MEDIA_BYTES) {
    return null;
  }
  const normMime = typeof rawMime === "string" ? rawMime.split(";")[0].trim().toLowerCase() : "";
  if (normMime.startsWith("image/")) {
    const detectedImg = detectImageMimeFromBuffer(buf);
    if (!detectedImg) return null;
    return { kind: "image", mimeType: detectedImg, data: cleaned, byteLength: buf.length };
  }
  if (normMime === "video/mp4" || normMime === "video/webm") {
    const detectedVid = detectVideoMimeFromBuffer(buf);
    if (!detectedVid) return null;
    return { kind: "video", mimeType: detectedVid, data: cleaned, byteLength: buf.length };
  }
  return null;
}

function parseMediaArray(rawList: unknown, maxCount: number): ValidatedMediaItem[] | null {
  if (rawList === undefined || rawList === null) return [];
  if (!Array.isArray(rawList) || rawList.length > maxCount) return null;
  const out: ValidatedMediaItem[] = [];
  for (const item of rawList) {
    if (!item || typeof item !== "object") return null;
    if (!(item as any).data) continue;
    const parsed = parseValidatedMediaItem((item as any).data, (item as any).mimeType);
    if (!parsed) return null;
    out.push(parsed);
  }
  return out;
}

async function startServer() {
  const app = express();
  app.set("trust proxy", 2);
  const PORT = Number(process.env.PORT) || 3000;

  const MAX_VIDEO_BUFFERS = 10;
  const MAX_VIDEO_CACHE_BYTES = 150 * 1024 * 1024;

  const downloadedVideoCache = new Map<string, { buffer: Buffer; mimeType: string }>();
  const completedJobsCache = new Map<string, { status: "done" | "error"; fileId?: string; error?: string }>();

  function getApiKey(): string {
    return (process.env.GEMINI_API_KEY || process.env.API_KEY || "").trim();
  }

  function getJobHmacKey(): Buffer {
    const configuredSecret = (
      process.env.FILE_TOKEN_SECRET ||
      process.env.OMNI_HMAC_SECRET ||
      getApiKey()
    ).trim();
    if (!configuredSecret) {
      return EPHEMERAL_FALLBACK_SECRET;
    }
    return crypto
      .createHmac("sha256", "transition-studio-job-hmac:v1")
      .update(`${process.env.APPLET_ID || ""}:${configuredSecret}`)
      .digest();
  }

  function safeVideoMimeType(mime?: unknown): string {
    if (typeof mime === "string") {
      const normalized = mime.split(";")[0].trim().toLowerCase();
      if (/^video\/(mp4|webm)$/i.test(normalized)) return normalized;
    }
    return "video/mp4";
  }

  function signJobId(interactionId: string, ownerKey: string): string {
    const sig = crypto
      .createHmac("sha256", getJobHmacKey())
      .update(`job:${ownerKey}:${interactionId}`)
      .digest("hex")
      .slice(0, 32);
    return `${interactionId}.${sig}`;
  }

  function verifyJobId(token: unknown, ownerKey: string): string | null {
    if (typeof token !== "string") return null;
    const trimmed = token.trim();
    const dot = trimmed.lastIndexOf(".");
    if (dot <= 0) return null;
    const interactionId = trimmed.slice(0, dot);
    const sig = trimmed.slice(dot + 1);
    if (!/^[a-zA-Z0-9_-]{1,128}$/.test(interactionId) || !/^[0-9a-f]{32}$/.test(sig)) {
      return null;
    }
    const expected = crypto
      .createHmac("sha256", getJobHmacKey())
      .update(`job:${ownerKey}:${interactionId}`)
      .digest("hex")
      .slice(0, 32);
    const a = Buffer.from(sig, "utf8");
    const b = Buffer.from(expected, "utf8");
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
    return interactionId;
  }

  function setCompletedJobBounded(
    jobToken: string,
    val: { status: "done" | "error"; fileId?: string; error?: string }
  ) {
    if (completedJobsCache.has(jobToken)) completedJobsCache.delete(jobToken);
    while (completedJobsCache.size >= 200) {
      const oldest = completedJobsCache.keys().next().value;
      if (!oldest) break;
      completedJobsCache.delete(oldest);
    }
    completedJobsCache.set(jobToken, val);
  }

  function cacheVideoBufferBounded(cacheKey: string, buffer: Buffer, mimeType: string) {
    if (buffer.length > MAX_VIDEO_CACHE_BYTES) return;
    if (downloadedVideoCache.has(cacheKey)) downloadedVideoCache.delete(cacheKey);
    let totalBytes = 0;
    for (const entry of downloadedVideoCache.values()) totalBytes += entry.buffer.length;
    while (
      downloadedVideoCache.size >= MAX_VIDEO_BUFFERS ||
      (downloadedVideoCache.size > 0 && totalBytes + buffer.length > MAX_VIDEO_CACHE_BYTES)
    ) {
      const oldest = downloadedVideoCache.keys().next().value;
      if (!oldest) break;
      const removed = downloadedVideoCache.get(oldest);
      if (removed) totalBytes -= removed.buffer.length;
      downloadedVideoCache.delete(oldest);
    }
    downloadedVideoCache.set(cacheKey, { buffer, mimeType });
  }

  function extractInteractionVideo(
    interaction: any
  ): { uri?: string; data?: string; mimeType?: string } | null {
    const direct = interaction?.output_video;
    if (direct && (direct.uri || direct.data)) {
      return { uri: direct.uri, data: direct.data, mimeType: direct.mime_type };
    }
    const outputs = Array.isArray(interaction?.outputs) ? interaction.outputs : [];
    for (const out of outputs) {
      if (out?.type === "video" && (out.uri || out.data)) {
        return { uri: out.uri, data: out.data, mimeType: out.mime_type };
      }
    }
    const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
    for (const step of steps) {
      if (step?.type === "model_output" && Array.isArray(step.content)) {
        for (const part of step.content) {
          if (part?.type === "video" && (part.uri || part.data)) {
            return { uri: part.uri, data: part.data, mimeType: part.mime_type };
          }
        }
      }
    }
    return null;
  }

  function extractInteractionTextOrError(interaction: any): string {
    const errMsg =
      interaction?.error?.message ||
      (typeof interaction?.error === "string" ? interaction.error : "");
    if (errMsg) return String(errMsg).slice(0, 240);
    if (typeof interaction?.output_text === "string" && interaction.output_text.trim()) {
      return interaction.output_text.trim().slice(0, 240);
    }
    let text = "";
    const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
    for (const step of steps) {
      if (step?.type === "model_output" && Array.isArray(step.content)) {
        for (const c of step.content) {
          if (c?.type === "text" && c.text) text += c.text;
        }
      }
    }
    return text.trim().slice(0, 240);
  }

  function sendVideoBufferWithRange(
    buffer: Buffer,
    mimeType: string,
    req: express.Request,
    res: express.Response
  ) {
    const total = buffer.length;
    res.setHeader("Content-Type", safeVideoMimeType(mimeType));
    res.setHeader("Accept-Ranges", "bytes");
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Content-Security-Policy", "default-src 'none'; sandbox");
    res.setHeader("Cache-Control", "private, no-store");

    const range = req.headers.range;
    if (typeof range === "string" && range.startsWith("bytes=")) {
      const [startStr, endStr] = range.slice(6).split("-");
      const start = startStr ? parseInt(startStr, 10) : 0;
      const end = endStr ? parseInt(endStr, 10) : total - 1;
      if (
        Number.isNaN(start) ||
        Number.isNaN(end) ||
        start < 0 ||
        end >= total ||
        start > end
      ) {
        res.status(416).setHeader("Content-Range", `bytes */${total}`).end();
        return;
      }
      res.status(206);
      res.setHeader("Content-Range", `bytes ${start}-${end}/${total}`);
      res.setHeader("Content-Length", String(end - start + 1));
      res.end(buffer.subarray(start, end + 1));
      return;
    }

    res.setHeader("Content-Length", String(total));
    res.end(buffer);
  }

  app.use(express.urlencoded({ limit: "64kb", extended: false }));
  app.use(express.json({ limit: "25mb" }));
  app.use((req, _res, next) => {
    if (req.body && typeof req.body === "object") {
      req.body = stripHttpOptions(req.body);
    }
    next();
  });

  app.use((err: any, _req: express.Request, res: express.Response, next: express.NextFunction) => {
    if (err?.type === "entity.too.large") {
      return res.status(413).json({ error: "Files too large. Please upload smaller media files." });
    }
    next(err);
  });

  app.get("/api/health", (_req, res) => {
    res.json({ status: "ok" });
  });

  app.use("/api", (req, res, next) => {
    if (!isAllowedRequestOrigin(req)) {
      res.status(401).json({ error: "Untrusted request origin." });
      return;
    }
    next();
  });

  app.post("/api/upscale", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("vid", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 2,
      ipMaxPerMinute: 8,
      clientMaxConcurrent: 2,
      clientMaxPerMinute: 6,
      globalMaxConcurrent: 12,
      globalMaxPerMinute: 36,
    });
    if (!release) {
      res.setHeader("Retry-After", "10");
      return res.status(429).json({
        error: "Too many concurrent video jobs. Please wait for current jobs to finish.",
      });
    }
    try {
      const parsedVid = parseValidatedMediaItem(req.body?.video, req.body?.mimeType || "video/mp4");
      if (!parsedVid || parsedVid.kind !== "video") {
        return res.status(400).json({ error: "Valid video payload is required." });
      }
      const target = req.body?.target === "4k" ? "4K (ultra high)" : "1080p (high)";
      const inputParts: any[] = [
        { type: "video", data: parsedVid.data, mime_type: parsedVid.mimeType },
        { type: "text", text: `Task: Upscale this video to ${target} resolution. Maintain exact content.` },
      ];
      return await startBackgroundVideoJob(ownerKey, res, {
        model: "gemini-omni-1.2-flash",
        input: [{ type: "user_input", content: inputParts }],
        system_instruction:
          "You are an AI video upscaler. Do not change the visual content, motion, or meaning. Simply increase the resolution and clarify details.",
        background: true,
        store: true,
        stream: false,
        response_format: { type: "video", delivery: "uri" },
      });
    } catch (error: any) {
      console.error("Error generating Upscale:", error);
      const status = Number(error?.status ?? error?.code) === 429 ? 429 : 500;
      if (status === 429) res.setHeader("Retry-After", "10");
      return res.status(status).json({ error: "Failed to start video upscale." });
    } finally {
      release();
    }
  });

  app.post("/api/omni", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("vid", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 2,
      ipMaxPerMinute: 8,
      clientMaxConcurrent: 2,
      clientMaxPerMinute: 6,
      globalMaxConcurrent: 12,
      globalMaxPerMinute: 36,
    });
    if (!release) {
      res.setHeader("Retry-After", "10");
      return res.status(429).json({
        error: "Too many concurrent video jobs. Please wait for current jobs to finish.",
      });
    }
    try {
      const { format, media, references, mode, video, mimeType, sourceMedia } = req.body || {};
      const safePrompt = typeof req.body?.prompt === "string" ? req.body.prompt.trim().slice(0, 4000) : "";
      const inputParts: any[] = [];
      let totalBytes = 0;

      if (mode === "extend") {
        const srcItems = parseMediaArray(sourceMedia, 4);
        const mainVid = parseValidatedMediaItem(video, mimeType || "video/mp4");
        if (!srcItems || !mainVid || mainVid.kind !== "video") {
          return res.status(400).json({ error: "Valid video and source media are required for extension." });
        }
        for (const item of srcItems) {
          totalBytes += item.byteLength;
          inputParts.push({ type: item.kind, data: item.data, mime_type: item.mimeType });
        }
        totalBytes += mainVid.byteLength;
        if (totalBytes > MAX_TOTAL_MEDIA_BYTES) {
          return res.status(413).json({ error: "Combined media exceeds maximum allowed size." });
        }
        inputParts.push({ type: "text", text: "Original source context above. Latest generated segment below:" });
        inputParts.push({ type: "video", data: mainVid.data, mime_type: mainVid.mimeType });
        inputParts.push({
          type: "text",
          text: `Extend this scene by 10 seconds, continuing the exact same shot, motion, lighting, subjects, and ambient audio. Use ALL provided footage — the original source media and the latest segment — as full context so layout, objects, and light remain consistent. ${safePrompt}`,
        });
      } else {
        const mediaItems = parseMediaArray(media, 4);
        const refItems = parseMediaArray(references, 3);
        if (!mediaItems || !refItems) {
          return res.status(400).json({ error: "Invalid media or reference payload." });
        }
        mediaItems.forEach((m, index) => {
          totalBytes += m.byteLength;
          if (index === 0) inputParts.push({ type: "text", text: "First frame:" });
          else if (index === 1) inputParts.push({ type: "text", text: "Last frame:" });
          inputParts.push({ type: m.kind, data: m.data, mime_type: m.mimeType });
        });
        for (const r of refItems) {
          if (r.kind !== "video") {
            return res.status(400).json({ error: "Style references must be MP4 or WebM videos." });
          }
          totalBytes += r.byteLength;
          inputParts.push({
            type: "text",
            text: "Style reference (do not copy content, match look/character/environment):",
          });
          inputParts.push({ type: "video", data: r.data, mime_type: r.mimeType });
        }
        if (totalBytes > MAX_TOTAL_MEDIA_BYTES) {
          return res.status(413).json({ error: "Combined media exceeds maximum allowed size." });
        }
        if (safePrompt) {
          inputParts.push({ type: "text", text: safePrompt });
        }
      }

      if (inputParts.length === 0) {
        return res.status(400).json({ error: "Prompt or media is required." });
      }

      const ALLOWED_FORMATS = new Set(["video", "image", "audio", "text"]);
      const safeFormat = typeof format === "string" && ALLOWED_FORMATS.has(format) ? format : "video";
      const responseFormat: any = { type: safeFormat };
      if (mode === "extend" && responseFormat.type === "video") {
        responseFormat.duration = "10s";
      }
      if (responseFormat.type === "video") {
        responseFormat.delivery = "uri";
      }

      return await startBackgroundVideoJob(ownerKey, res, {
        model: "gemini-omni-1.2-flash",
        input: [{ type: "user_input", content: inputParts }],
        system_instruction:
          "You are a world-class visual effects AI specializing in seamless frame interpolation, scene extension, and continuous camera movements. You generate high-quality video that starts exactly on the First frame and ends exactly on the Last frame in a single, continuous, uncut shot. NEVER use hard cuts. NEVER hallucinate new characters. Maintain strict temporal consistency. You execute named transition techniques — object portals, whip pans, match morphs, sky drops, foreground wipes, and time-lapse transformations — boldly and completely. The technique specified in the prompt is the creative priority.",
        background: true,
        store: true,
        stream: false,
        response_format: responseFormat,
      });
    } catch (error: any) {
      console.error("Error generating Omni output:", error);
      const status = Number(error?.status ?? error?.code) === 429 ? 429 : 500;
      if (status === 429) res.setHeader("Retry-After", "10");
      return res.status(status).json({ error: "Failed to start video generation." });
    } finally {
      release();
    }
  });

  async function startBackgroundVideoJob(
    ownerKey: string,
    res: express.Response,
    createParams: Record<string, any>
  ) {
    const apiKey = getApiKey();
    if (!apiKey) {
      return res.status(500).json({ error: "Service is not configured." });
    }
    const client = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { "User-Agent": "aistudio-build" } },
    });
    const interaction: any = await (client as any).interactions.create(createParams, {
      timeout: 60000,
    });
    const rawInteractionId = typeof interaction?.id === "string" ? interaction.id.trim() : "";
    if (!/^[a-zA-Z0-9_-]{1,128}$/.test(rawInteractionId)) {
      throw new Error("Upstream video service returned an invalid interaction ID.");
    }
    const jobId = signJobId(rawInteractionId, ownerKey);
    return res.json({ jobId });
  }

  app.get("/api/job/:id", async (req, res): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("poll", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 8,
      ipMaxPerMinute: 120,
      clientMaxConcurrent: 6,
      clientMaxPerMinute: 90,
      globalMaxConcurrent: 48,
      globalMaxPerMinute: 720,
    });
    if (!release) {
      res.setHeader("Retry-After", "5");
      return res.status(429).json({ error: "Polling too quickly." });
    }
    try {
      const apiKey = getApiKey();
      if (!apiKey) {
        return res.status(500).json({ error: "Service is not configured." });
      }
      const jobToken = String(req.params.id || "");
      const rawInteractionId = verifyJobId(jobToken, ownerKey);
      if (!rawInteractionId) {
        return res.status(404).json({ error: "Unknown job." });
      }

      const cached = completedJobsCache.get(jobToken);
      if (cached) {
        return res.json({ status: cached.status, error: cached.error });
      }

      const client = new GoogleGenAI({
        apiKey,
        httpOptions: { headers: { "User-Agent": "aistudio-build" } },
      });
      const interaction: any = await (client as any).interactions.get(rawInteractionId);
      const status = String(interaction?.status || "");

      if (
        status === "in_progress" ||
        status === "queued" ||
        status === "requires_continuation"
      ) {
        return res.json({ status: "pending" });
      }

      if (
        status === "failed" ||
        status === "cancelled" ||
        status === "incomplete" ||
        status === "budget_exceeded"
      ) {
        const errorMsg = `Video generation ${status.replace(/_/g, " ")}.`;
        setCompletedJobBounded(jobToken, { status: "error", error: errorMsg });
        return res.json({ status: "error", error: errorMsg });
      }

      if (status !== "completed") {
        return res.json({ status: "pending" });
      }

      const videoOut = extractInteractionVideo(interaction);
      if (videoOut?.uri) {
        const fileIdMatch = /\/files\/([a-zA-Z0-9_-]{1,128})(?::|$)/.exec(videoOut.uri);
        const rawFileId =
          fileIdMatch && !fileIdMatch[1].startsWith("environment-") ? fileIdMatch[1] : null;
        if (!rawFileId) {
          const errorMsg = "Generated video reference was invalid.";
          setCompletedJobBounded(jobToken, { status: "error", error: errorMsg });
          return res.json({ status: "error", error: errorMsg });
        }
        const canonicalFileName = `files/${rawFileId}`;
        if (!/^files\/[a-zA-Z0-9_-]{1,128}$/.test(canonicalFileName)) {
          return res.status(400).json({ error: "Invalid video file identifier." });
        }
        const fileInfo = await client.files.get({ name: canonicalFileName });
        const fileState = String((fileInfo?.state as any)?.name || fileInfo?.state || "");
        if (fileState === "PROCESSING" || fileState === "STATE_UNSPECIFIED") {
          return res.json({ status: "pending" });
        }
        if (fileState === "FAILED") {
          const errorMsg = "Generated video failed during file processing.";
          setCompletedJobBounded(jobToken, { status: "error", error: errorMsg });
          return res.json({ status: "error", error: errorMsg });
        }
        setCompletedJobBounded(jobToken, { status: "done", fileId: rawFileId });
        return res.json({ status: "done" });
      }

      if (videoOut?.data) {
        const buf = Buffer.from(videoOut.data, "base64");
        if (buf.length > MAX_VIDEO_CACHE_BYTES) {
          const errorMsg = "Generated video exceeds maximum allowed size.";
          setCompletedJobBounded(jobToken, { status: "error", error: errorMsg });
          return res.json({ status: "error", error: errorMsg });
        }
        cacheVideoBufferBounded(rawInteractionId, buf, safeVideoMimeType(videoOut.mimeType));
        setCompletedJobBounded(jobToken, { status: "done" });
        return res.json({ status: "done" });
      }

      const refusal = extractInteractionTextOrError(interaction) || "No video output received.";
      setCompletedJobBounded(jobToken, { status: "error", error: refusal });
      return res.json({ status: "error", error: refusal });
    } catch (error: any) {
      console.error("Error polling Omni job:", error);
      const status = Number(error?.status ?? error?.code) === 429 ? 429 : 500;
      return res.status(status).json({ error: "Failed to poll job status." });
    } finally {
      release();
    }
  });

  const sendJobVideo = async (req: express.Request, res: express.Response): Promise<any> => {
    const ownerKey = requireClientKey(req);
    if (!ownerKey) {
      return res.status(400).json({ error: "Missing or invalid x-client-id header." });
    }
    const release = acquireMultiRateSlot("dl", getClientIpKey(req), ownerKey, {
      ipMaxConcurrent: 4,
      ipMaxPerMinute: 48,
      clientMaxConcurrent: 4,
      clientMaxPerMinute: 36,
      globalMaxConcurrent: 24,
      globalMaxPerMinute: 240,
    });
    if (!release) {
      res.setHeader("Retry-After", "5");
      return res.status(429).json({ error: "Too many video download requests." });
    }
    try {
      const apiKey = getApiKey();
      if (!apiKey) {
        return res.status(500).json({ error: "Service is not configured." });
      }
      const jobToken = String(req.params.id || "");
      const rawInteractionId = verifyJobId(jobToken, ownerKey);
      if (!rawInteractionId) {
        return res.status(404).json({ error: "Result not ready." });
      }

      const cachedBuf = downloadedVideoCache.get(rawInteractionId);
      if (cachedBuf) {
        return sendVideoBufferWithRange(cachedBuf.buffer, cachedBuf.mimeType, req, res);
      }

      let rawFileId = completedJobsCache.get(jobToken)?.fileId || null;
      if (!rawFileId) {
        const client = new GoogleGenAI({
          apiKey,
          httpOptions: { headers: { "User-Agent": "aistudio-build" } },
        });
        const interaction: any = await (client as any).interactions.get(rawInteractionId);
        if (String(interaction?.status || "") !== "completed") {
          return res.status(404).json({ error: "Result not ready." });
        }
        const videoOut = extractInteractionVideo(interaction);
        if (videoOut?.data) {
          const buf = Buffer.from(videoOut.data, "base64");
          const mime = safeVideoMimeType(videoOut.mimeType);
          cacheVideoBufferBounded(rawInteractionId, buf, mime);
          return sendVideoBufferWithRange(buf, mime, req, res);
        }
        if (videoOut?.uri) {
          const m = /\/files\/([a-zA-Z0-9_-]{1,128})(?::|$)/.exec(videoOut.uri);
          rawFileId = m && !m[1].startsWith("environment-") ? m[1] : null;
        }
      }

      if (
        !rawFileId ||
        !/^[a-zA-Z0-9_-]{1,128}$/.test(rawFileId) ||
        rawFileId.startsWith("environment-")
      ) {
        return res.status(404).json({ error: "Result not ready." });
      }

      const canonicalUrl = `https://generativelanguage.googleapis.com/v1beta/files/${encodeURIComponent(rawFileId)}:download?alt=media`;
      const upstream = await fetch(canonicalUrl, {
        headers: { "x-goog-api-key": apiKey },
        redirect: "error",
      });
      if (!upstream.ok) {
        const errStatus = upstream.status === 404 ? 404 : upstream.status === 429 ? 429 : 500;
        return res.status(errStatus).json({
          error: "Failed to retrieve finished render.",
        });
      }
      const buffer = Buffer.from(await upstream.arrayBuffer());
      const mimeType = safeVideoMimeType(upstream.headers.get("content-type"));
      cacheVideoBufferBounded(rawInteractionId, buffer, mimeType);
      return sendVideoBufferWithRange(buffer, mimeType, req, res);
    } catch (error: any) {
      console.error("Error streaming Omni video:", error);
      return res.status(500).json({ error: "Failed to stream video." });
    } finally {
      release();
    }
  };

  app.get("/api/job/:id/result", sendJobVideo);
  app.get("/api/videos/:id", sendJobVideo);

  const isProductionRuntime = (): boolean =>
    process.env.NODE_ENV === "production" ||
    Boolean((process.env.K_SERVICE || "").trim()) ||
    Boolean((process.env.APP_URL || "").trim());

  app.use("/api", (_req: any, res: any) => {
    res.status(404).json({ error: "API endpoint not found." });
  });

  if (!isProductionRuntime()) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath, { dotfiles: "ignore" }));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
