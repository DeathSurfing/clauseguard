import type { Metadata } from "next";

import { DocumentsHome } from "@/components/documents-home";

export const metadata: Metadata = {
  title: "Contracts",
};

export default function HomePage() {
  return <DocumentsHome />;
}
