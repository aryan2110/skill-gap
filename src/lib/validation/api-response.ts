import { NextResponse } from "next/server";
import { ZodError } from "zod";
import { ConfigMissingError } from "@/lib/env";
import { GeminiApiError } from "@/lib/ai/gemini-client";

export function apiErrorResponse(err: unknown, fallbackMessage = "Internal server error") {
  if (err instanceof ConfigMissingError || err instanceof GeminiApiError) {
    return NextResponse.json(
      { error: { code: err.code, message: err.message } },
      { status: err.statusCode },
    );
  }

  if (err instanceof ZodError) {
    return NextResponse.json(
      {
        error: {
          code: "VALIDATION_ERROR",
          message: "Request validation failed.",
          issues: err.issues.map((i) => ({ path: i.path.join("."), message: i.message })),
        },
      },
      { status: 400 },
    );
  }

  if (err instanceof Error) {
    return NextResponse.json(
      {
        error: {
          code: "REQUEST_FAILED",
          message: err.message || fallbackMessage,
        },
      },
      { status: 500 },
    );
  }

  return NextResponse.json(
    { error: { code: "INTERNAL_ERROR", message: fallbackMessage } },
    { status: 500 },
  );
}
