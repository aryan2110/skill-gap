import { NextResponse } from "next/server";
import { z } from "zod";
import { getOrCreateSession, requireExistingSession } from "@/lib/auth/session";
import { connectToMongo } from "@/lib/db/connection";
import { CandidateProfileModel } from "@/lib/db/models";
import { CandidateProfileSaveInputSchema } from "@/lib/ai/schemas";
import { apiErrorResponse } from "@/lib/validation/api-response";

const PutProfileBodySchema = z.object({
  profile: CandidateProfileSaveInputSchema,
  sourceMode: z.enum(["resume_ai", "manual"]).default("manual"),
});

export async function GET() {
  try {
    const session = await requireExistingSession();
    if (!session) {
      return NextResponse.json({ profile: null });
    }
    await connectToMongo();
    const doc = await CandidateProfileModel.findOne({ ownerSessionId: session.sessionId }).lean();
    if (!doc) {
      return NextResponse.json({ profile: null });
    }
    return NextResponse.json({
      profile: {
        id: doc._id.toString(),
        revision: doc.revision,
        schemaVersion: doc.schemaVersion,
        profileSummary: doc.profileSummary,
        skills: doc.skills,
        education: doc.education,
        experience: doc.experience,
        projects: doc.projects,
        certifications: doc.certifications,
        completedCourses: doc.completedCourses,
        relevantCoursework: doc.relevantCoursework ?? [],
        languages: doc.languages ?? [],
        additionalInfo: doc.additionalInfo ?? [],
        extractionWarnings: doc.extractionWarnings,
        updatedAt: doc.updatedAt,
      },
    });
  } catch (err) {
    return apiErrorResponse(err);
  }
}

export async function PUT(req: Request) {
  try {
    const session = await getOrCreateSession();
    const body = PutProfileBodySchema.parse(await req.json());
    await connectToMongo();

    const existing = await CandidateProfileModel.findOne({ ownerSessionId: session.sessionId });
    const nextRevision = existing ? existing.revision + 1 : 1;

    const updated = await CandidateProfileModel.findOneAndUpdate(
      { ownerSessionId: session.sessionId },
      {
        $set: {
          ...body.profile,
          revision: nextRevision,
          expiresAt: session.expiresAt,
          extractionMeta: {
            provider: "gemini",
            model: process.env.GEMINI_MODEL || "gemini-3.5-flash-lite",
            promptVersion: "resume-profile.v2",
            sourceMode: body.sourceMode,
          },
        },
      },
      { upsert: true, new: true },
    ).lean();

    return NextResponse.json({
      profile: {
        id: updated._id.toString(),
        revision: updated.revision,
        schemaVersion: updated.schemaVersion,
        profileSummary: updated.profileSummary,
        skills: updated.skills,
        education: updated.education,
        experience: updated.experience,
        projects: updated.projects,
        certifications: updated.certifications,
        completedCourses: updated.completedCourses,
        relevantCoursework: updated.relevantCoursework ?? [],
        languages: updated.languages ?? [],
        additionalInfo: updated.additionalInfo ?? [],
        extractionWarnings: updated.extractionWarnings,
        updatedAt: updated.updatedAt,
      },
    });
  } catch (err) {
    return apiErrorResponse(err);
  }
}

export async function DELETE() {
  try {
    const session = await requireExistingSession();
    if (session) {
      await connectToMongo();
      await CandidateProfileModel.deleteOne({ ownerSessionId: session.sessionId });
    }
    return NextResponse.json({ deleted: true });
  } catch (err) {
    return apiErrorResponse(err);
  }
}
