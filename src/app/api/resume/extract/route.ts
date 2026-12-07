import { NextResponse } from "next/server";
import { z } from "zod";
import { getOrCreateSession } from "@/lib/auth/session";
import { generateStructuredJson } from "@/lib/ai/gemini-client";
import { normalizeAndValidateCandidateProfile } from "@/lib/ai/normalize-profile";
import { RUNTIME_PROMPTS } from "@/lib/ai/prompts";
import { apiErrorResponse } from "@/lib/validation/api-response";
import { checkRateLimit } from "@/lib/validation/rate-limit";

const ExtractResumeRequestSchema = z.object({
  resumeText: z.string().min(30, "Resume text is too short.").max(60_000),
  consentAccepted: z.literal(true, {
    errorMap: () => ({ message: "Explicit consent is required before AI extraction." }),
  }),
});

const NormalizedProfileSchema = z.unknown().transform((val) =>
  normalizeAndValidateCandidateProfile(val),
);

export async function POST(req: Request) {
  try {
    const session = await getOrCreateSession();
    const rate = checkRateLimit(`resume:${session.sessionId}`, 10, 60_000);
    if (!rate.allowed) {
      return NextResponse.json(
        { error: { code: "RATE_LIMITED", message: "Too many requests. Please wait a moment." } },
        { status: 429 },
      );
    }

    const body = ExtractResumeRequestSchema.parse(await req.json());
    const prompt = RUNTIME_PROMPTS.RESUME_PROFILE;

    const draft = await generateStructuredJson({
      systemInstruction: prompt.systemInstruction,
      userPrompt: `Extract a structured CandidateProfileDraft JSON from the following resume text:\n\n${body.resumeText}`,
      schema: NormalizedProfileSchema,
    });

    return NextResponse.json({ draft, promptVersion: prompt.id });
  } catch (err) {
    console.error("[resume/extract] extraction failed:", err instanceof Error ? err.message : err);
    return apiErrorResponse(err, "Could not extract profile from resume text.");
  }
}
