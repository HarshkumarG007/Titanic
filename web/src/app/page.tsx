import React from "react";
import { AtlanticArchiveExperience } from "@/components/AtlanticArchiveExperience";
import archiveRaw from "@/data/atlantic_archive_core_v2.json";
import provenanceRaw from "@/data/image_provenance.json";
import type { AtlanticArchivePayload, ImageProvenanceItem } from "@/lib/types";

export default function HomePage() {
  const data = archiveRaw as unknown as AtlanticArchivePayload;
  const provenance = provenanceRaw as unknown as ImageProvenanceItem[];

  return <AtlanticArchiveExperience data={data} provenance={provenance} />;
}
