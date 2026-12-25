import type { Playbook, Rule } from "./types";

/**
 * Mock of the versioned playbook served by `GET /v1/rules`.
 *
 * Rule ids, titles, requirements, risk maps and citations follow
 * `playbooks/indic_legal.yaml` (playbook v2). The mock carries English fallback
 * wording only; the real playbook also ships Hindi and Hinglish fallbacks.
 */

const RULES: Rule[] = [
  {
    id: "liability_cap",
    title: "Liability cap",
    issue: "liability",
    clauseType: "Liability",
    basis: "playbook_position",
    severity: "high",
    risk: { accept: "low", redline: "medium", escalate: "critical" },
    requirement: {
      en: "Aggregate liability under the agreement must be capped at the fees paid in the twelve months before the claim. Unlimited liability, and liability for indirect or consequential loss, must not be accepted.",
      hi: "अनुबंध के अंतर्गत कुल देयता दावे से पहले के बारह महीनों में भुगतान किए गए शुल्क तक सीमित होनी चाहिए। असीमित देयता तथा अप्रत्यक्ष या परिणामी हानि की देयता स्वीकार नहीं की जानी चाहिए।",
    },
    fallback: {
      en: "Either party's aggregate liability under this Agreement shall not exceed the fees paid by Customer in the twelve (12) months preceding the claim. Neither party shall be liable for indirect, incidental, special, or consequential damages, or for loss of profits, revenue, or data.",
    },
    citations: [
      {
        instrument: "Indian Contract Act, 1872",
        provision: "Sections 23 and 73",
        note: "General limits on enforceable agreements and the measure of damages. The twelve-month cap is a ClauseGuard commercial position, not a statutory mandate.",
      },
    ],
  },
  {
    id: "indemnity",
    title: "Indemnity",
    issue: "indemnity",
    clauseType: "Indemnity",
    basis: "playbook_position",
    severity: "high",
    risk: { accept: "low", redline: "medium", escalate: "critical" },
    requirement: {
      en: "Indemnity must be mutual, limited to third-party claims arising from the indemnifying party's breach or negligence, and must not require a party to indemnify the other for its own negligence.",
      hi: "क्षतिपूर्ति पारस्परिक होनी चाहिए, केवल क्षतिपूर्ति देने वाले पक्ष के उल्लंघन या लापरवाही से उत्पन्न तीसरे पक्ष के दावों तक सीमित होनी चाहिए, और किसी पक्ष को दूसरे पक्ष की अपनी लापरवाही के लिए क्षतिपूर्ति करने की आवश्यकता नहीं होनी चाहिए।",
    },
    fallback: {
      en: "Each party shall indemnify the other against third-party claims to the extent arising from the indemnifying party's breach of this Agreement or negligence. This indemnity does not cover a party's own negligence or wilful misconduct.",
    },
    citations: [
      {
        instrument: "Indian Contract Act, 1872",
        provision: "Sections 124 and 125",
        note: "Contract of indemnity and the indemnity-holder's rights. Mutual and fault-based scope are ClauseGuard playbook positions.",
      },
    ],
  },
  {
    id: "termination",
    title: "Termination",
    issue: "termination",
    clauseType: "Termination",
    basis: "playbook_position",
    severity: "medium",
    risk: { accept: "low", redline: "medium", escalate: "high" },
    requirement: {
      en: "Either party may terminate for convenience on thirty days' written notice. Termination for material breach must allow a thirty-day cure period.",
      hi: "कोई भी पक्ष तीस दिनों के लिखित नोटिस पर सुविधा के लिए अनुबंध समाप्त कर सकता है। गंभीर उल्लंघन के लिए समाप्ति में तीस दिनों की सुधार अवधि दी जानी चाहिए।",
    },
    fallback: {
      en: "Either party may terminate this Agreement for convenience upon thirty (30) days' written notice. Either party may terminate for material breach if the breach remains uncured thirty (30) days after written notice.",
    },
    citations: [
      {
        instrument: "Indian Contract Act, 1872",
        provision: "General contract law",
        note: "Termination mechanics are contractual. The notice and cure periods are ClauseGuard playbook positions.",
      },
    ],
  },
  {
    id: "payment",
    title: "Payment terms",
    issue: "payment",
    clauseType: "Payment",
    basis: "playbook_position",
    severity: "medium",
    risk: { accept: "low", redline: "medium", escalate: "high" },
    requirement: {
      en: "Undisputed invoices must be paid within forty-five days of receipt. Late-payment interest must not exceed the contractual rate, and payment must not be conditional on unrelated obligations.",
      hi: "अविवादित चालान प्राप्ति के पैंतालीस दिनों के भीतर भुगतान किए जाने चाहिए। विलंब भुगतान ब्याज संविदात्मक दर से अधिक नहीं होना चाहिए, और भुगतान को असंबंधित दायित्वों पर निर्भर नहीं बनाया जाना चाहिए।",
    },
    fallback: {
      en: "Customer shall pay each undisputed invoice within forty-five (45) days of receipt. Late payments shall accrue interest at 1% per month. Payment may not be withheld for a dispute concerning a different invoice.",
    },
    citations: [
      {
        instrument: "Indian Contract Act, 1872",
        provision: "Sections 37 and 73",
        note: "Performance of contractual obligations and damages. The 45-day period is a ClauseGuard playbook position.",
      },
      {
        instrument: "Interest Act, 1978",
        provision: "Section 3",
        note: "Interest on certain debts and damages.",
      },
    ],
  },
  {
    id: "data_protection",
    title: "Data protection",
    issue: "data",
    clauseType: "Data protection",
    basis: "statute_grounded",
    severity: "critical",
    risk: { accept: "low", redline: "high", escalate: "critical" },
    requirement: {
      en: "Processing of personal data must comply with the Digital Personal Data Protection Act, 2023. The clause must state the purpose, require valid consent where applicable, provide grievance redressal, and require breach notification without undue delay.",
      hi: "व्यक्तिगत डेटा का प्रसंस्करण डिजिटल व्यक्तिगत डेटा संरक्षण अधिनियम, 2023 के अनुरूप होना चाहिए। खंड में उद्देश्य स्पष्ट होना चाहिए, जहाँ लागू हो वैध सहमति आवश्यक होनी चाहिए, शिकायत निवारण उपलब्ध होना चाहिए, और बिना अनुचित देरी के उल्लंघन की सूचना देना आवश्यक है।",
    },
    fallback: {
      en: "Supplier shall process personal data only for the purposes set out in Schedule A, obtain valid consent where required under the Digital Personal Data Protection Act, 2023, maintain a grievance-redressal mechanism, and notify Customer of any personal data breach without undue delay. Cross-border transfers require Customer's prior written authorisation.",
    },
    citations: [
      {
        instrument: "Digital Personal Data Protection Act, 2023",
        provision: "Sections 5, 6, 8, 13 and 16",
        note: "Notice, consent, general obligations of a Data Fiduciary, grievance redressal, and cross-border transfer. Verify the current rules and notifications before relying on this clause.",
      },
    ],
  },
  {
    id: "ip_ownership",
    title: "Intellectual property ownership",
    issue: "ip",
    clauseType: "Intellectual property",
    basis: "statute_grounded",
    severity: "high",
    risk: { accept: "low", redline: "high", escalate: "critical" },
    requirement: {
      en: "Customer must own all deliverables and work product created specifically for it. Supplier may retain pre-existing materials and a licence to reuse generic know-how, but not ownership of Customer-specific deliverables.",
      hi: "ग्राहक को उसके लिए विशेष रूप से तैयार किए गए सभी डिलिवरेबल्स और कार्य-उत्पाद का स्वामित्व होना चाहिए। आपूर्तिकर्ता पूर्व-विद्यमान सामग्री और सामान्य जानकारी के पुनः उपयोग का लाइसेंस रख सकता है, लेकिन ग्राहक-विशिष्ट डिलिवरेबल्स का स्वामित्व नहीं।",
    },
    fallback: {
      en: "All deliverables created specifically for Customer under this Agreement shall vest in Customer upon payment. Supplier retains ownership of its pre-existing materials and a licence to use generic know-how, but not ownership of Customer-specific deliverables.",
    },
    citations: [
      {
        instrument: "Copyright Act, 1957",
        provision: "Sections 17 to 19",
        note: "Ownership and assignment of copyright. The allocation of deliverables is a contractual position; specialist advice is required for software and employee inventions.",
      },
    ],
  },
  {
    id: "dispute_resolution",
    title: "Dispute resolution",
    issue: "dispute",
    clauseType: "Dispute resolution",
    basis: "statute_grounded",
    severity: "high",
    risk: { accept: "low", redline: "medium", escalate: "high" },
    requirement: {
      en: "Disputes must be resolved by arbitration seated in India under the Arbitration and Conciliation Act, 1996, before a neutral arbitrator, with the seat specified. Exclusive foreign jurisdiction is not acceptable for an Indian contract.",
      hi: "विवादों का समाधान मध्यस्थता और सुलह अधिनियम, 1996 के अंतर्गत भारत में स्थित मध्यस्थता द्वारा तटस्थ मध्यस्थ के समक्ष किया जाना चाहिए, और स्थान निर्दिष्ट होना चाहिए। भारतीय अनुबंध के लिए अनन्य विदेशी अधिकारक्षेत्र स्वीकार्य नहीं है।",
    },
    fallback: {
      en: "Any dispute arising out of or in connection with this Agreement shall be finally resolved by arbitration seated in Bengaluru, India, under the Arbitration and Conciliation Act, 1996, before a sole neutral arbitrator. The language of the arbitration shall be English or Hindi, as agreed by the parties.",
    },
    citations: [
      {
        instrument: "Arbitration and Conciliation Act, 1996",
        provision: "Sections 7, 20 and 28",
        note: "Arbitration agreement, place of arbitration, and rules applicable to the substance of the dispute. Confirm the latest amendments and the chosen seat's rules.",
      },
    ],
  },
  {
    id: "employment_noncompete",
    title: "Post-employment non-compete",
    issue: "employment",
    clauseType: "Work restraint",
    basis: "statute_grounded",
    severity: "critical",
    risk: { accept: "low", redline: "high", escalate: "critical" },
    requirement: {
      en: "Post-employment non-compete restrictions are generally void in India under section 27 of the Indian Contract Act, 1872. The clause must not restrain an employee from lawful employment after termination; confidentiality and IP assignment may survive.",
      hi: "भारतीय अनुबंध अधिनियम, 1872 की धारा 27 के अंतर्गत सेवा-पश्चात गैर-प्रतिस्पर्धा प्रतिबंध आमतौर पर शून्य हैं। खंड कर्मचारी को समाप्ति के बाद वैध रोजगार से नहीं रोक सकता; गोपनीयता और बौद्धिक संपदा समर्पण लागू रह सकते हैं।",
    },
    fallback: {
      en: "Employee agrees that confidentiality and intellectual property obligations survive termination. Nothing in this Agreement restricts Employee from accepting lawful employment after termination, or from working in any industry or for any employer after termination.",
    },
    citations: [
      {
        instrument: "Indian Contract Act, 1872",
        provision: "Section 27",
        note: "Agreements in restraint of trade are void. Reasonable confidentiality and IP protections may survive termination.",
      },
    ],
  },
];

export const MOCK_PLAYBOOK: Playbook = {
  version: "2",
  jurisdiction: "India",
  primaryLanguage: "hi",
  supportedLanguages: ["hi", "en", "hi-en"],
  disclaimer:
    "These are ClauseGuard playbook positions, not legal advice. A requirement may be stricter than the law, and a fallback is not a substitute for advice from an Indian-qualified lawyer.",
  rules: RULES,
};

export const MOCK_RULE_BY_ID = new Map(
  MOCK_PLAYBOOK.rules.map((rule) => [rule.id, rule]),
);
