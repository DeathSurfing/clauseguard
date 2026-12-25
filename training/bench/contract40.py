"""One synthetic 40-clause services contract, the same bytes on every run.

Every clause was written for this repository; none comes from a real contract.
`types` records what each clause was written to be about. It describes the mix
and is not an evaluation label.

    python training/bench/contract40.py contract40.docx
"""

from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from typing import NamedTuple
from xml.sax.saxutils import escape


class Clause(NamedTuple):
    title: str
    types: tuple[str, ...]
    text: str


OTHER = ("other",)

CLAUSES = (
    Clause("DEFINITIONS", OTHER, "In this Agreement, \"Services\" means the software support and advisory work described in Schedule A, \"Working Day\" means a day on which banks in Pune are open, and \"Term\" means the period starting on the Effective Date. Headings are for reference only and do not affect how a clause is read."),
    Clause("SCOPE OF SERVICES", OTHER, "Supplier shall perform the Services with reasonable skill and care and shall assign staff who hold the qualifications listed in Schedule A. Customer may ask for a change to the Services in writing, and Supplier shall respond with an estimate within five Working Days."),
    Clause("CUSTOMER RESPONSIBILITIES", OTHER, "Customer shall give Supplier timely access to its premises, test systems and a named contact who can answer questions about the Services. Supplier is excused from a missed milestone to the extent that a delay in this access caused it."),
    Clause("FEES", ("payment",), "Customer shall pay the monthly fee stated in Schedule B. The fee covers all staff, travel within the city and standard tools. Supplier may revise the fee once in each contract year by giving sixty days written notice of the new amount."),
    Clause("INVOICES", ("payment",), "Supplier shall raise an invoice at the end of each month. Customer shall pay every undisputed amount within ninety days of the date it receives the invoice, by bank transfer to the account printed on that invoice."),
    Clause("LATE AMOUNTS", ("payment",), "Any undisputed amount that remains unpaid after its due date carries simple interest at one percent per month from the due date until it is paid. Customer shall tell Supplier about a disputed invoice within ten days and shall pay the part that is not in dispute."),
    Clause("SET OFF", ("payment",), "Customer may deduct from any invoice, at any time and without notice, any sum that Customer believes Supplier owes it under this or any other arrangement, whether or not that sum is agreed or has fallen due."),
    Clause("CAP ON LIABILITY", ("liability",), "Except for fraud, wilful misconduct and death or personal injury, the total liability of each party arising out of this Agreement in a contract year shall not exceed the fees paid and payable in that year."),
    Clause("EXTENT OF LIABILITY", ("liability",), "Supplier shall be liable without any monetary limit for every loss, damage or cost that Customer suffers in connection with the Services, including loss of profit, loss of business and any other indirect loss, whatever the cause."),
    Clause("EXCLUDED LOSSES", ("liability",), "Neither party is liable to the other for loss of anticipated profit, loss of goodwill or any indirect or remote loss, even if it had been told that such a loss was possible."),
    Clause("SUPPLIER INDEMNITY", ("indemnity",), "Supplier shall indemnify Customer against third party claims that arise from a breach of this Agreement by Supplier, provided that Customer notifies Supplier promptly, allows Supplier to conduct the defence and takes reasonable steps to reduce the loss."),
    Clause("CUSTOMER HELD HARMLESS", ("indemnity",), "Supplier shall indemnify and hold harmless Customer, its directors and its agents from all claims, penalties and losses of any kind, including those caused wholly or partly by the negligence or deliberate act of Customer."),
    Clause("TERMINATION BY CUSTOMER", ("termination",), "Customer may terminate this Agreement at any moment, for any reason or for none, with immediate effect and without prior notice. No amount is payable to Supplier for work in progress on the date of termination."),
    Clause("TERMINATION FOR BREACH", ("termination",), "Either party may terminate this Agreement by thirty days written notice if the other commits a material breach and does not cure it within that period. Fees for work done up to the date of termination remain payable."),
    Clause("RENEWAL", ("termination",), "This Agreement renews automatically for further periods of three years unless Supplier receives a written notice of non renewal from Customer at least one hundred and eighty days before the current period ends."),
    Clause("PERSONAL DATA", ("data_protection",), "Supplier shall process personal data only on the written instructions of Customer and for the purposes listed in Schedule C, shall keep reasonable security safeguards in place, and shall delete or return the personal data when those purposes end."),
    Clause("USE OF CUSTOMER DATA", ("data_protection",), "Supplier may collect, combine, analyse and share the personal data of the users of Customer for any purpose that Supplier considers useful to its business, and may keep that data for as long as it wishes."),
    Clause("DATA INCIDENTS", ("data_protection",), "On learning of unauthorised access to personal data, Supplier shall inform Customer without delay, describe the records affected, and cooperate with any notice that Customer must send to the Data Protection Board or to the individuals concerned."),
    Clause("OWNERSHIP OF DELIVERABLES", ("intellectual_property",), "On full payment, Supplier assigns to Customer all intellectual property rights in the deliverables made specifically for Customer. Supplier keeps its existing tools and grants Customer a perpetual licence to use any of them that form part of a deliverable."),
    Clause("INVENTIONS", ("intellectual_property",), "Everything that Supplier or its staff create, conceive or improve during the Term, whether or not it relates to the Services and whether or not it is made with Customer equipment, belongs to Customer from the moment it is created."),
    Clause("LICENCE BACK", ("intellectual_property",), "Customer grants Supplier a non exclusive licence for the Term to copy and modify the logos, documents and source code that Customer provides, solely so that Supplier can perform the Services."),
    Clause("ARBITRATION", ("dispute_resolution",), "Any dispute arising out of this Agreement shall be referred to a sole arbitrator appointed by both parties under the Arbitration and Conciliation Act, 1996. The seat is Pune and the proceedings shall be in English."),
    Clause("APPOINTMENT OF ARBITRATOR", ("dispute_resolution",), "Disputes shall be decided by a sole arbitrator whom the managing director of Customer shall choose alone. Supplier waives any objection to the person chosen, including an objection based on a connection with Customer."),
    Clause("GOVERNING LAW", ("dispute_resolution",), "This Agreement is governed by the laws of England, and the courts of London have exclusive jurisdiction over every claim, although both parties are Indian companies and the Services are performed in India."),
    Clause("WORK AFTER THE ENGAGEMENT", ("work_restraint",), "For three years after this engagement ends, the consultant shall not join, advise or start any business anywhere in India that competes with Customer, whether as an employee, a partner or an investor."),
    Clause("EXCLUSIVITY DURING THE TERM", ("work_restraint",), "While the engagement continues, the consultant shall not work for a direct competitor of Customer without written consent. This restriction ends on the last day of the engagement."),
    Clause("PAYMENT CLAIMS AND LIMITS", ("payment", "liability"), "Customer shall pay each invoice within thirty days of receipt. If Customer pays late, its liability for the delay is limited to interest at one percent per month, and the total liability of Supplier for any invoice period is limited to the fee invoiced for that period."),
    Clause("EXIT AND DATA RETURN", ("termination", "data_protection"), "Either party may terminate this Agreement by sixty days written notice. Within fifteen days of termination Supplier shall return all personal data to Customer in a common format, erase the remaining copies, and certify in writing that it has done so."),
    Clause("INFRINGEMENT CLAIMS", ("intellectual_property", "indemnity"), "Supplier confirms that it owns or has licensed the intellectual property rights in every deliverable. Supplier shall indemnify Customer against any claim that a deliverable infringes the copyright, patent or trade mark of another person."),
    Clause("FEES ON EARLY EXIT", ("termination", "payment"), "If Customer terminates this Agreement before the end of the first year, Customer shall pay the invoices raised up to that date and a closing fee equal to one month of charges within forty five days of the termination date."),
    Clause("CONFIDENTIAL INFORMATION", OTHER, "Each party shall keep the business and technical information of the other secret, use it only to perform this Agreement, and share it only with staff who need it. This duty does not apply to information that is already public or that a court orders a party to disclose."),
    Clause("EVENTS BEYOND CONTROL", OTHER, "A party is not in breach for a delay caused by flood, earthquake, epidemic, war or another event beyond its reasonable control. It shall tell the other party within three Working Days and resume its work as soon as the event has passed."),
    Clause("NOTICES", OTHER, "A notice under this Agreement shall be in writing and sent by registered post or by email to the address stated on the first page. A notice sent by email is received on the next Working Day."),
    Clause("ASSIGNMENT", OTHER, "Neither party may transfer this Agreement or any right under it to another person without the written consent of the other. Consent shall not be refused for a transfer within the same group of companies."),
    Clause("INSURANCE", OTHER, "During the Term Supplier shall maintain professional and public risk insurance with an insurer registered in India and shall show Customer the current certificates once a year on request."),
    Clause("MEETINGS AND REPORTS", OTHER, "The project managers shall meet every fortnight. Supplier shall circulate a written report two days before each meeting that lists completed tasks, open questions and the plan for the following fortnight."),
    Clause("PUBLIC STATEMENTS", OTHER, "Neither party shall issue a press release or use the name of the other in marketing material without prior written approval of the exact wording and the place where it will appear."),
    Clause("WAIVER", OTHER, "A delay in using a right under this Agreement is not a waiver of that right. A waiver is valid only if it is in writing, signed by the party giving it, and refers to the specific event."),
    Clause("ENTIRE AGREEMENT", OTHER, "This document and its schedules contain everything the parties have agreed about their subject and replace all earlier letters, proposals and conversations. A change is valid only if both parties sign it."),
    Clause("COUNTERPARTS", OTHER, "This Agreement may be signed in two or more counterparts, each of which is an original and which together form one document. A scanned signature sent by email is as good as an ink signature."),
)


def build_docx() -> bytes:
    """The contract as a DOCX. Fixed zip dates keep the bytes identical."""
    paragraphs = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
        for number, clause in enumerate(CLAUSES, 1)
        for text in (f"{number}. {clause.title}", clause.text)
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paragraphs}</w:body></w:document>"
    )
    parts = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>",
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>",
        "word/document.xml": document,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for name, content in parts.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system = 0
            archive.writestr(info, content.encode("utf-8"))
    return buffer.getvalue()


def main() -> None:
    if len(CLAUSES) != 40:
        raise SystemExit(f"expected 40 clauses, found {len(CLAUSES)}")
    data = build_docx()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "wb") as out:
            out.write(data)
    counts: dict[str, int] = {}
    for clause in CLAUSES:
        key = " + ".join(clause.types)
        counts[key] = counts.get(key, 0) + 1
    print(f"{len(CLAUSES)} clauses, longest {max(len(c.text) for c in CLAUSES)} characters")
    print(f"sha256 {hashlib.sha256(data).hexdigest()}")
    for key, count in sorted(counts.items()):
        print(f"  {count:2} {key}")


if __name__ == "__main__":
    main()
