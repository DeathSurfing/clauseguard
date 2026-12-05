import type { Metadata } from "next";

import { RulesBrowser } from "@/components/rules-browser";

export const metadata: Metadata = {
  title: "Playbook",
};

export default function RulesPage() {
  return <RulesBrowser />;
}
