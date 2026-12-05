"use client";

import { useEffect, useState } from "react";

import { getLocalDocument } from "@/lib/local-store";

/**
 * Show the original PDF bytes stored in this browser. The API is stateless, so
 * the preview is the exact file the user uploaded, not a server render.
 */
export function PdfPreview({ documentId }: { documentId: string }) {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    let objectUrl: string | null = null;

    getLocalDocument(documentId)
      .then((record) => {
        if (!active || !record || record.kind !== "pdf") return;
        objectUrl = URL.createObjectURL(
          new Blob([record.bytes], { type: "application/pdf" }),
        );
        setUrl(objectUrl);
      })
      .catch(() => {
        // A missing preview must not block the review.
      });

    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [documentId]);

  if (!url) return null;

  return (
    <div className="mb-4 overflow-hidden rounded-lg border border-line bg-panel">
      <iframe title="Original PDF" src={url} className="h-[520px] w-full" />
    </div>
  );
}
