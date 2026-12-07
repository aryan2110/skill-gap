import { GoogleGenAI } from "@google/genai";
import { z } from "zod";
import { getServerEnv, requireGeminiConfig } from "@/lib/env";
import type { SourceRef } from "@/lib/ai/schemas";
import { classifyPublisherDomain } from "@/lib/source-verification/policy";

export interface GroundedSearchOutput {
  text: string;
  sources: SourceRef[];
  webSearchQueries?: string[];
  resolvedUrlMap?: Record<string, string>;
  urlRetrievalStatuses?: Record<string, string>;
}

async function resolveGroundingRedirectUrl(uri: string): Promise<string> {
  if (!uri.includes("vertexaisearch.cloud.google.com/grounding-api-redirect")) {
    return uri;
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 4000);
  try {
    const res = await fetch(uri, {
      method: "HEAD",
      redirect: "follow",
      signal: controller.signal,
    });
    if (res.url && /^https?:\/\//i.test(res.url) && !res.url.includes("vertexaisearch.cloud.google.com")) {
      return res.url;
    }
    const location = res.headers.get("location");
    if (location && /^https?:\/\//i.test(location)) {
      return location;
    }
    return uri;
  } catch {
    return uri;
  } finally {
    clearTimeout(timer);
  }
}

export class GeminiApiError extends Error {
  readonly statusCode: number;
  readonly code: string;

  constructor(code: string, message: string, statusCode = 502) {
    super(message);
    this.name = "GeminiApiError";
    this.code = code;
    this.statusCode = statusCode;
  }
}

function classifyProviderError(
  err: unknown,
  context: "structured" | "grounded_search" | "url_context" = "structured",
): {
  retryable503: boolean;
  mapped: GeminiApiError;
} {
  const msg = err instanceof Error ? err.message : String(err);
  const lower = msg.toLowerCase();

  if (lower.includes("401") || lower.includes("403") || lower.includes("api_key_invalid") || lower.includes("permission_denied")) {
    return {
      retryable503: false,
      mapped: new GeminiApiError(
        "GEMINI_AUTH_ERROR",
        "Gemini API authentication or permission failed. Verify GEMINI_API_KEY and project permissions in Google AI Studio.",
        403,
      ),
    };
  }

  if (lower.includes("404") || lower.includes("not_found")) {
    return {
      retryable503: false,
      mapped: new GeminiApiError(
        "GEMINI_MODEL_NOT_FOUND",
        "The configured Gemini model ID was not found or is unavailable for this API key.",
        404,
      ),
    };
  }

  if (lower.includes("429") || lower.includes("resource_exhausted") || lower.includes("quota")) {
    if (context === "grounded_search") {
      return {
        retryable503: false,
        mapped: new GeminiApiError(
          "GEMINI_SEARCH_BILLING_OR_QUOTA",
          "Google Search grounding returned 429 (quota/billing limit). Enable Gemini Developer API Paid Tier billing on this project in Google AI Studio (a consumer Google AI Pro subscription does not upgrade API billing), or inspect up to 3 official URLs / use Job Description mode.",
          429,
        ),
      };
    }
    return {
      retryable503: false,
      mapped: new GeminiApiError(
        "GEMINI_QUOTA_EXCEEDED",
        "AI request quota was reached. Please wait a moment and try again, or verify your Gemini API billing tier.",
        429,
      ),
    };
  }

  if (
    lower.includes("400") ||
    lower.includes("invalid_argument") ||
    lower.includes("not supported") ||
    lower.includes("unsupported")
  ) {
    return {
      retryable503: false,
      mapped: new GeminiApiError(
        "GEMINI_UNSUPPORTED_REQUEST",
        "The requested AI tool or model configuration is not supported on this account tier.",
        400,
      ),
    };
  }

  if (lower.includes("503") || lower.includes("unavailable") || lower.includes("overloaded")) {
    return {
      retryable503: true,
      mapped: new GeminiApiError(
        "GEMINI_SERVICE_UNAVAILABLE",
        "The AI service is temporarily busy. Please try again shortly.",
        503,
      ),
    };
  }

  return {
    retryable503: false,
    mapped: new GeminiApiError(
      "GEMINI_REQUEST_FAILED",
      "The AI request could not be completed. Your entered data has been preserved.",
      502,
    ),
  };
}

function logGeminiUsage(
  operation: string,
  model: string,
  response: {
    usageMetadata?: {
      promptTokenCount?: number;
      candidatesTokenCount?: number;
      totalTokenCount?: number;
    };
    candidates?: Array<{
      groundingMetadata?: {
        webSearchQueries?: string[];
        groundingChunks?: unknown[];
      };
    }>;
  },
): void {
  const usage = response.usageMetadata;
  const gm = response.candidates?.[0]?.groundingMetadata;
  const searchQueries = gm?.webSearchQueries?.filter(Boolean).length ?? 0;
  const chunkCount = gm?.groundingChunks?.length ?? 0;
  console.info(
    `[gemini] op=${operation} model=${model} promptTokens=${usage?.promptTokenCount ?? 0} outputTokens=${usage?.candidatesTokenCount ?? 0} totalTokens=${usage?.totalTokenCount ?? 0} searchQueries=${searchQueries} groundingChunks=${chunkCount}`,
  );
}

export async function generateStructuredJson<T>(options: {
  systemInstruction: string;
  userPrompt: string;
  schema: z.ZodType<T, z.ZodTypeDef, unknown>;
  maxOutputTokens?: number;
}): Promise<T> {
  const { apiKey, model, timeoutMs } = requireGeminiConfig();
  const ai = new GoogleGenAI({ apiKey });

  let lastError: unknown;
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const response = await ai.models.generateContent({
        model,
        contents: options.userPrompt,
        config: {
          systemInstruction: options.systemInstruction,
          responseMimeType: "application/json",
          maxOutputTokens: options.maxOutputTokens ?? 4096,
          temperature: 0.1,
          abortSignal: controller.signal,
        },
      });

      logGeminiUsage("structured_json", model, response);
      const rawText = response.text ?? "";
      const parsed = JSON.parse(rawText);
      return options.schema.parse(parsed);
    } catch (err) {
      lastError = err;
      if (err instanceof z.ZodError || err instanceof SyntaxError) {
        // Do not blindly retry schema/JSON errors with extra quota calls
        console.error("[gemini] structured JSON validation failed:", err.message);
        throw new GeminiApiError(
          "AI_OUTPUT_VALIDATION_FAILED",
          "The AI response did not match the expected structure. Please try again.",
          422,
        );
      }

      const classified = classifyProviderError(err, "structured");
      if (classified.retryable503 && attempt === 0) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        continue;
      }
      throw classified.mapped;
    } finally {
      clearTimeout(timer);
    }
  }

  throw classifyProviderError(lastError, "structured").mapped;
}

export async function runGroundedSearch(options: {
  systemInstruction: string;
  queryPrompt: string;
  useUrlContext?: boolean;
}): Promise<GroundedSearchOutput> {
  const env = getServerEnv();
  if (env.GEMINI_SEARCH_MODE !== "grounded") {
    throw new GeminiApiError(
      "SEARCH_GROUNDING_DISABLED",
      "Automatic Google Search grounding is disabled in free mode (GEMINI_SEARCH_MODE=off).",
      400,
    );
  }

  const { apiKey, model, timeoutMs } = requireGeminiConfig();
  const ai = new GoogleGenAI({ apiKey });

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const tools: Array<Record<string, unknown>> = [{ googleSearch: {} }];
    if (options.useUrlContext) {
      tools.push({ urlContext: {} });
    }

    const response = await ai.models.generateContent({
      model,
      contents: options.queryPrompt,
      config: {
        systemInstruction: options.systemInstruction,
        tools,
        maxOutputTokens: 4096,
        temperature: 0.1,
        abortSignal: controller.signal,
      },
    });

    logGeminiUsage("grounded_search", model, response);
    const retrievedAt = new Date().toISOString();
    const gm = response.candidates?.[0]?.groundingMetadata;
    const chunks = gm?.groundingChunks ?? [];
    const supports = gm?.groundingSupports ?? [];
    const webSearchQueries = gm?.webSearchQueries?.filter(Boolean) ?? [];

    const uniqueRawChunks: Array<{ idx: number; uri: string; title: string | null }> = [];
    const seenRawUris = new Set<string>();
    for (let idx = 0; idx < chunks.length; idx += 1) {
      const chunk = chunks[idx];
      const uri = chunk?.web?.uri;
      if (!uri || seenRawUris.has(uri)) continue;
      seenRawUris.add(uri);
      uniqueRawChunks.push({ idx, uri, title: chunk.web?.title ?? null });
    }

    // Resolve up to 12 Google grounding redirect URIs concurrently (4s timeout each)
    const resolvedEntries = await Promise.all(
      uniqueRawChunks.slice(0, 12).map(async (item) => ({
        ...item,
        resolvedUrl: await resolveGroundingRedirectUrl(item.uri),
      })),
    );

    const seenCanonical = new Set<string>();
    const sources: SourceRef[] = [];
    const resolvedUrlMap: Record<string, string> = {};

    for (const entry of resolvedEntries) {
      const canonicalUrl = entry.resolvedUrl;
      if (seenCanonical.has(canonicalUrl)) continue;
      seenCanonical.add(canonicalUrl);
      resolvedUrlMap[entry.uri] = canonicalUrl;

      // If still a redirect wrapper, classify using title when it looks like a hostname
      const classifyInput =
        canonicalUrl.includes("vertexaisearch.cloud.google.com") && entry.title
          ? entry.title
          : canonicalUrl;
      const classified = classifyPublisherDomain(classifyInput);
      const supportText =
        supports
          .find((s) => s.groundingChunkIndices?.includes(entry.idx))
          ?.segment?.text?.slice(0, 300) ?? null;

      sources.push({
        sourceRefId: `src_${sources.length + 1}`,
        title: entry.title || classified.domain,
        url: canonicalUrl,
        domain: classified.domain,
        publisherType: classified.publisherType,
        publisher: classified.publisher,
        providerCitationText: supportText,
        retrievedAt,
        publicationOrValidityDate: null,
      });
    }

    return {
      text: response.text ?? "",
      sources,
      webSearchQueries,
      resolvedUrlMap,
    };
  } catch (err) {
    console.error("[gemini] grounded_search error:", err instanceof Error ? err.message : err);
    throw classifyProviderError(err, "grounded_search").mapped;
  } finally {
    clearTimeout(timer);
  }
}

export async function inspectUrlsWithContext(options: {
  urls: string[];
  systemInstruction: string;
  prompt: string;
}): Promise<GroundedSearchOutput> {
  const cappedUrls = options.urls.slice(0, 3);
  if (cappedUrls.length === 0) {
    return { text: "", sources: [] };
  }

  const { apiKey, model, timeoutMs } = requireGeminiConfig();
  const ai = new GoogleGenAI({ apiKey });
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await ai.models.generateContent({
      model,
      contents: `${options.prompt}\n\nInspect ONLY these URLs:\n${cappedUrls.join("\n")}`,
      config: {
        systemInstruction: options.systemInstruction,
        tools: [{ urlContext: {} }],
        maxOutputTokens: 4096,
        temperature: 0.1,
        abortSignal: controller.signal,
      },
    });

    logGeminiUsage("url_context", model, response);
    const retrievedAt = new Date().toISOString();
    const urlMeta =
      (
        response.candidates?.[0] as
          | {
              urlContextMetadata?: {
                urlMetadata?: Array<{
                  retrievedUrl?: string;
                  urlRetrievalStatus?: string;
                }>;
              };
            }
          | undefined
      )?.urlContextMetadata?.urlMetadata ?? [];

    const urlRetrievalStatuses: Record<string, string> = {};
    for (const m of urlMeta) {
      if (m.retrievedUrl && m.urlRetrievalStatus) {
        urlRetrievalStatuses[m.retrievedUrl] = m.urlRetrievalStatus;
      }
    }

    const verifiedUrls =
      urlMeta.length > 0
        ? cappedUrls.filter((uri) => {
            const match = urlMeta.find((m) => m.retrievedUrl === uri);
            if (!match) return true;
            const ok = match.urlRetrievalStatus === "URL_RETRIEVAL_STATUS_SUCCESS";
            if (!ok) {
              console.warn(
                `[gemini] url_context could not retrieve ${uri}: ${match.urlRetrievalStatus}`,
              );
            }
            return ok;
          })
        : cappedUrls;

    const sources: SourceRef[] = verifiedUrls.map((uri, idx) => {
      const classified = classifyPublisherDomain(uri);
      return {
        sourceRefId: `src_${idx + 1}`,
        title: classified.domain,
        url: uri,
        domain: classified.domain,
        publisherType: classified.publisherType,
        publisher: classified.publisher,
        providerCitationText: null,
        retrievedAt,
        publicationOrValidityDate: null,
      };
    });

    return {
      text: response.text ?? "",
      sources,
      urlRetrievalStatuses,
    };
  } catch (err) {
    console.error("[gemini] url_context error:", err instanceof Error ? err.message : err);
    throw classifyProviderError(err, "url_context").mapped;
  } finally {
    clearTimeout(timer);
  }
}
