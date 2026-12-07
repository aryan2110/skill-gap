import { NextResponse } from "next/server";
import mongoose from "mongoose";
import { requireExistingSession } from "@/lib/auth/session";
import { connectToMongo } from "@/lib/db/connection";
import { AnalysisReportModel } from "@/lib/db/models";
import { apiErrorResponse } from "@/lib/validation/api-response";

export async function GET(
  _req: Request,
  context: { params: Promise<{ id: string }> },
) {
  try {
    const session = await requireExistingSession();
    if (!session) {
      return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "No active session." } }, { status: 401 });
    }
    const { id } = await context.params;
    if (!mongoose.Types.ObjectId.isValid(id)) {
      return NextResponse.json({ error: { code: "NOT_FOUND", message: "Report not found." } }, { status: 404 });
    }

    await connectToMongo();
    const doc = await AnalysisReportModel.findOne({
      _id: id,
      ownerSessionId: session.sessionId,
    }).lean();

    if (!doc) {
      return NextResponse.json({ error: { code: "NOT_FOUND", message: "Report not found." } }, { status: 404 });
    }

    return NextResponse.json({
      report: {
        id: doc._id.toString(),
        profileRevision: doc.profileRevision,
        profileSnapshot: doc.profileSnapshot ?? null,
        occupationId: doc.occupationId ?? null,
        qualificationId: doc.qualificationId ?? null,
        occupationCatalogueVersion: doc.occupationCatalogueVersion ?? null,
        courseCatalogueVersion: doc.courseCatalogueVersion ?? null,
        aiModelId: doc.aiModelId ?? null,
        promptVersions: doc.promptVersions ?? {},
        preferredTrainingLocation: doc.preferredTrainingLocation ?? null,
        targetRequirements: doc.targetRequirements,
        comparisonReport: doc.comparisonReport,
        researchResult: doc.researchResult,
        recommendationResult: doc.recommendationResult,
        createdAt: doc.createdAt,
      },
    });
  } catch (err) {
    return apiErrorResponse(err);
  }
}

export async function DELETE(
  _req: Request,
  context: { params: Promise<{ id: string }> },
) {
  try {
    const session = await requireExistingSession();
    if (!session) {
      return NextResponse.json({ error: { code: "UNAUTHORIZED", message: "No active session." } }, { status: 401 });
    }
    const { id } = await context.params;
    if (!mongoose.Types.ObjectId.isValid(id)) {
      return NextResponse.json({ error: { code: "NOT_FOUND", message: "Report not found." } }, { status: 404 });
    }

    await connectToMongo();
    const res = await AnalysisReportModel.deleteOne({
      _id: id,
      ownerSessionId: session.sessionId,
    });

    if (res.deletedCount === 0) {
      return NextResponse.json({ error: { code: "NOT_FOUND", message: "Report not found." } }, { status: 404 });
    }

    return NextResponse.json({ deleted: true });
  } catch (err) {
    return apiErrorResponse(err);
  }
}
