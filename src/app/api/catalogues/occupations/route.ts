import { NextResponse } from "next/server";
import { getOccupationCatalogue, searchOccupations } from "@/lib/catalogues";
import { apiErrorResponse } from "@/lib/validation/api-response";

export async function GET(req: Request) {
  try {
    const { searchParams } = new URL(req.url);
    const sectorId = searchParams.get("sectorId") ?? undefined;
    const query = searchParams.get("q") ?? undefined;

    const catalogue = getOccupationCatalogue();
    const occupations = searchOccupations({ sectorId, query });

    return NextResponse.json({
      schemaVersion: catalogue.schemaVersion,
      sourceAuthority: catalogue.sourceAuthority,
      importedAt: catalogue.importedAt,
      sectors: catalogue.sectors,
      occupations,
    });
  } catch (err) {
    return apiErrorResponse(err, "Could not load official occupation catalogue.");
  }
}
