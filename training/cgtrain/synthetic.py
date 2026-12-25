"""Clauses we wrote for rule and decision pairs the real data does not cover.

Everything here is invented for this project. No lawyer has checked the labels,
and good results on it say nothing about real contracts.

Each cell keeps separate wordings for training, validation and the held-out set.
A held-out wording is never seen in training, but one author wrote all three, so
the held-out set is easier than unseen contracts.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

ROLES = [
    ("Supplier", "Customer"),
    ("Vendor", "Client"),
    ("Service Provider", "Customer"),
    ("Contractor", "Company"),
]
SLOTS = {
    "ok_days": ["fifteen (15)", "thirty (30)", "45", "forty-five (45)"],
    "late_days": ["sixty (60)", "75", "ninety (90)", "120"],
    "high_rate": ["3%", "4%", "five per cent (5%)"],
    "multiple": ["two", "three", "five"],
    "city": ["Mumbai", "New Delhi", "Bengaluru", "Hyderabad", "Chennai", "Pune"],
}

# (rule, decision) -> split -> [(language, wording)]. {s} is the party that
# supplies, {c} the party that pays.
CELLS: dict[tuple[str, str], dict[str, list[tuple[str, str]]]] = {
    ("liability_cap", "accept"): {
        "train": [
            ("en", "Each party's total liability arising out of this Agreement is limited to the fees paid by {c} during the twelve months before the event giving rise to the claim. Neither party is liable for indirect or consequential loss."),
            ("en", "Save for amounts already due, the aggregate liability of {s} and of {c} shall in no case exceed the charges actually paid in the preceding twelve (12) month period, and loss of profit, loss of revenue and other consequential losses are excluded for both."),
            ("en", "LIMITATION OF LIABILITY. The maximum amount recoverable by one party from the other, on any legal basis, equals the fees paid in the 12 months ending on the date the claim arose. Special, incidental and indirect damages cannot be recovered."),
            ("en", "The parties agree a mutual cap on damages: twelve months' fees as paid by {c} before the claim. No party shall answer for remote, indirect or consequential damage of the other."),
            ("hi", "प्रत्येक पक्ष का कुल दायित्व दावा उत्पन्न होने से पूर्व के बारह महीनों में चुकाई गई फीस की राशि तक सीमित रहेगा। अप्रत्यक्ष अथवा परिणामी नुकसान के लिए कोई पक्ष जिम्मेदार नहीं होगा।"),
            ("hi-en", "Dono parties ki total liability claim se pehle ke 12 months mein pay ki gayi fees tak limited rahegi, aur indirect ya consequential loss ke liye koi party liable nahi hogi."),
        ],
        "validation": [
            ("en", "Neither {s} nor {c} shall be required to pay the other more, in total, than the sums {c} paid under this Agreement in the year leading up to the claim, and both waive any claim to consequential damages."),
            ("hi-en", "Is contract mein liability ki upper limit pichhle barah mahine ki paid fees hai, dono sides ke liye, aur loss of profit jaise indirect nuksaan shamil nahi hain."),
        ],
        "heldout": [
            ("en", "Claims under or relating to this Agreement are capped, for either side and in aggregate, at whatever {c} has paid over the prior twelve months. Loss of data, goodwill or anticipated savings and any other indirect loss is not recoverable."),
            ("en", "A party in breach shall compensate the other for direct loss only, up to a combined ceiling equal to one year of fees paid immediately before the claim was notified."),
            ("en", "Liability ceiling: 100% of fees received by {s} from {c} in the 12 months prior to the claim. The ceiling protects both parties equally. Consequential loss: excluded."),
            ("hi", "इस करार से जुड़े सभी दावों में किसी भी पक्ष से वसूली जाने वाली अधिकतम रकम पिछले एक वर्ष में अदा की गई फीस के बराबर होगी, और परोक्ष हानि की भरपाई नहीं की जाएगी।"),
            ("hi-en", "Kisi bhi claim par dono parties maximum utna hi pay karengi jitni fees Customer ne claim se pehle ke ek saal mein di thi; consequential damages bilkul nahi milenge."),
        ],
    },
    ("liability_cap", "redline"): {
        "train": [
            ("en", "{c} shall be liable to {s} for all losses and damages arising under this Agreement without any monetary limit."),
            ("en", "The liability of {c} under this Agreement is unlimited and includes indirect, incidental and consequential loss suffered by {s}."),
            ("en", "Each party's liability shall be limited to {multiple} times the total fees payable over the whole term of this Agreement."),
            ("en", "{c} accepts responsibility for loss of profits, loss of business and other consequential damages of {s} resulting from any breach by {c}."),
            ("en", "No limitation of liability applies to this Agreement. A party in breach shall make good the full loss of the other party."),
            ("hi", "इस अनुबंध के अंतर्गत ग्राहक की देयता की कोई सीमा नहीं होगी और इसमें परिणामी हानि भी शामिल होगी।"),
            ("hi-en", "Is Agreement ke under Customer ki liability unlimited hogi aur usme indirect aur consequential loss bhi cover hoga."),
        ],
        "validation": [
            ("en", "In case of breach {c} must reimburse {s} for every loss that follows, direct or indirect, whatever the amount."),
            ("en", "The aggregate liability of either party is capped at the total contract value for the five-year term."),
        ],
        "heldout": [
            ("en", "There shall be no upper limit on the damages that {s} may recover from {c}."),
            ("en", "Should {c} fail to perform, it shall pay {s} the resulting lost revenue, lost profits and other knock-on losses in full."),
            ("en", "The parties' liability to each other shall not exceed {multiple} times the annual fees, and such liability extends to consequential loss."),
            ("hi", "उल्लंघन होने पर ग्राहक आपूर्तिकर्ता को हुई समस्त हानि, जिसमें लाभ की हानि भी सम्मिलित है, बिना किसी अधिकतम सीमा के चुकाएगा।"),
            ("hi-en", "Agar Customer breach karta hai to use Supplier ka poora nuksaan bharna hoga, koi cap apply nahi hoga."),
        ],
    },
    ("liability_cap", "escalate"): {
        "train": [
            ("en", "{s} shall have no liability of any kind to {c}, including for its own fraud, wilful misconduct, gross negligence, or death or personal injury caused by it."),
            ("en", "The directors, shareholders and employees of {c} shall be jointly and severally liable, in their personal capacity, for every obligation of {c} under this Agreement."),
            ("en", "Liability shall be limited to the Agreed Amount, except where the Agreed Amount does not apply, in which case it shall be such sum as {s} considers fair."),
            ("en", "{c} gives up every right and remedy it may have in law against {s} for loss caused by {s}, whether or not deliberate, and shall not approach any court for compensation."),
            ("hi", "आपूर्तिकर्ता अपने स्वयं के कपट, जानबूझकर किए गए कदाचार या मृत्यु एवं शारीरिक चोट के लिए भी किसी प्रकार उत्तरदायी नहीं होगा।"),
            ("hi-en", "Customer ke directors personally aur jointly liable honge har us loss ke liye jo Supplier claim karega, aur Supplier apne fraud ke liye bhi liable nahi hoga."),
        ],
        "validation": [
            ("en", "The liability cap in Annexure F applies unless Clause 9 or Clause 14 applies, and where both apply the higher or lower amount shall prevail as the context requires."),
            ("en", "{s} excludes liability for deliberate default and for injury to any person, and {c} shall bear all such liability in its place."),
        ],
        "heldout": [
            ("en", "Nothing {s} does or fails to do, even dishonestly or on purpose, shall make it answerable to {c} for any loss."),
            ("en", "The promoters of {c} shall stand personally answerable, together with their heirs, for all present and future dues and losses of {s}."),
            ("en", "Damages are capped at the Liability Amount. The Liability Amount may be a fixed sum, a percentage of fees or unlimited, as the parties may understand from time to time."),
            ("hi", "ग्राहक के निदेशक और उनके परिवारजन आपूर्तिकर्ता की प्रत्येक हानि के लिए व्यक्तिगत रूप से जिम्मेदार माने जाएंगे।"),
            ("hi-en", "Supplier jaan-boojh kar ki gayi galti ya dhokhe ke liye bhi zimmedar nahi hoga, aur Customer court mein damages claim nahi kar sakta."),
        ],
    },
    ("payment", "accept"): {
        "train": [
            ("en", "{c} shall pay each undisputed invoice within {ok_days} days of receiving it. Overdue sums carry interest at 1% per month."),
            ("en", "PAYMENT TERMS. {s} will invoice monthly. {c} will pay undisputed amounts no later than {ok_days} days after the invoice is received, and a dispute about one invoice does not hold up payment of another."),
            ("en", "Invoices that are not in dispute fall due {ok_days} days from receipt. If payment is late, interest runs at the rate stated in this Agreement and no higher."),
            ("en", "{c} may query an invoice within ten days. The part that is not queried shall be paid within {ok_days} days of receipt of the invoice."),
            ("hi", "ग्राहक निर्विवाद बिल मिलने के तीस दिनों के भीतर उसका भुगतान करेगा तथा देरी होने पर अनुबंध में तय दर से ब्याज देगा।"),
            ("hi-en", "Customer undisputed invoice receive hone ke 30 days ke andar payment karega; late hone par agreed rate se hi interest lagega."),
        ],
        "validation": [
            ("en", "Payment of all correct invoices is to be made by bank transfer within {ok_days} days after {c} receives them; late sums bear simple interest at the contract rate."),
            ("hi-en", "Har sahi invoice ka paisa milne ki date se 45 din ke andar bank transfer se diya jayega."),
        ],
        "heldout": [
            ("en", "{c} agrees to settle {s}'s bills, so far as they are not contested, inside {ok_days} days of delivery of the bill, failing which 1% monthly interest shall apply."),
            ("en", "Fees are billed in arrears. The due date is {ok_days} days from the day the invoice reaches {c}. Withholding is allowed only for the disputed portion of that same invoice."),
            ("en", "Unless {c} raises a dispute, it shall remit the invoiced amount by the {ok_days} day period following receipt; default interest is limited to the contractual rate."),
            ("hi", "जिन चालानों पर कोई विवाद नहीं है, उनकी राशि चालान मिलने के पैंतालीस दिन के अंदर बैंक खाते में जमा की जाएगी।"),
            ("hi-en", "Bill milne ke pandrah din ke andar Customer undisputed amount clear karega aur delay par sirf contract wala interest dega."),
        ],
    },
    ("payment", "redline"): {
        "train": [
            ("en", "{c} shall pay each invoice within {late_days} days from the end of the month in which it is received."),
            ("en", "Invoices shall be payable {late_days} days after receipt, and any delay attracts interest at {high_rate} per month compounded monthly."),
            ("en", "{s} shall be paid only after {c} has received the corresponding payment from its own end client."),
            ("en", "{c} may hold back payment of all invoices until {s} has completed its obligations under any other agreement between the parties."),
            ("en", "Fees are due immediately on presentation of the invoice, and late payment shall bear interest at {high_rate} for every week of delay."),
            ("hi", "ग्राहक प्रत्येक चालान का भुगतान प्राप्ति के नब्बे (90) दिनों के भीतर करेगा।"),
            ("hi-en", "Customer invoice ka payment 90 days ke andar karega, aur payment tabhi hoga jab Customer ko apne client se paisa milega."),
        ],
        "validation": [
            ("en", "The payment period for all invoices is {late_days} days, counted from the date {c} approves the invoice."),
            ("en", "Payment to {s} is conditional on {s} renewing its separate maintenance contract with {c}."),
        ],
        "heldout": [
            ("en", "{c} will clear bills raised by {s} in the ordinary course, normally {late_days} days after they come in."),
            ("en", "No sum falls due to {s} until the project owner has paid {c} for the same work."),
            ("en", "A late invoice shall carry a charge of {high_rate} per week, irrespective of the interest rate stated elsewhere in this Agreement."),
            ("hi", "चालान की राशि एक सौ बीस दिन बाद देय होगी और विलंब पर पाँच प्रतिशत प्रति माह ब्याज लगेगा।"),
            ("hi-en", "Payment 75 din baad milega, aur jab tak Supplier doosre project ka kaam poora nahi karta tab tak koi bill clear nahi hoga."),
        ],
    },
    ("data_protection", "accept"): {
        "train": [
            ("en", "{s} shall process personal data solely for the purposes listed in Schedule A, on the basis of valid consent where the Digital Personal Data Protection Act, 2023 requires it, shall run a grievance-redressal process for individuals, and shall report any personal data breach to {c} without undue delay."),
            ("en", "Personal data is used only to deliver the services described in Annexure 1. {s} will obtain consent as the Digital Personal Data Protection Act, 2023 requires, name a grievance officer, and tell {c} promptly of any data breach. Transfers outside India need {c}'s written approval."),
            ("en", "DATA PROTECTION. In line with the DPDP Act, 2023, {s} (a) limits processing to the stated purpose of payroll administration, (b) collects consent where needed, (c) answers grievances through a published contact, and (d) notifies breaches without undue delay."),
            ("hi", "आपूर्तिकर्ता व्यक्तिगत डेटा का उपयोग केवल अनुसूची में बताए गए उद्देश्य के लिए करेगा, डिजिटल व्यक्तिगत डेटा संरक्षण अधिनियम, 2023 के अनुसार सहमति लेगा, शिकायत अधिकारी नियुक्त करेगा और डेटा उल्लंघन की सूचना तुरंत देगा।"),
            ("hi-en", "Supplier personal data sirf Schedule mein likhe purpose ke liye use karega, DPDP Act, 2023 ke hisaab se consent lega, grievance officer rakhega aur data breach hone par Customer ko turant batayega."),
        ],
        "validation": [
            ("en", "{s} handles personal data for order fulfilment only. It follows the Digital Personal Data Protection Act, 2023, takes consent where the Act calls for it, offers individuals a grievance channel, and alerts {c} to a breach as soon as it can."),
        ],
        "heldout": [
            ("en", "For the sole purpose of providing customer support, {s} may process personal data supplied by {c}. It must hold any consent the 2023 Digital Personal Data Protection Act demands, resolve complaints through a designated grievance officer, and inform {c} of breaches at the earliest."),
            ("en", "{s} undertakes to keep to the purposes notified in Schedule 2 when handling personal data, to secure consent wherever the DPDP Act, 2023 so provides, to maintain a mechanism for redressing grievances and to give prompt notice of any breach."),
            ("hi", "व्यक्तिगत डेटा केवल सेवा देने के घोषित प्रयोजन से संसाधित होगा; 2023 के डेटा संरक्षण अधिनियम के अनुसार सहमति ली जाएगी, शिकायतों का निवारण होगा और उल्लंघन की जानकारी बिना देरी दी जाएगी।"),
            ("hi-en", "Personal data ka use sirf batayi gayi service ke liye hoga, DPDP Act 2023 ke under zaroori consent liya jayega, complaints ke liye grievance contact hoga, aur breach ki khabar bina deri di jayegi."),
        ],
    },
    ("termination", "accept"): {
        "train": [
            ("en", "Either party may end this Agreement for convenience by giving the other thirty days' notice in writing. If a party commits a material breach, the other may terminate where the breach is not remedied within thirty days of written notice."),
            ("en", "TERMINATION. (a) Without cause: by {s} or {c} on 30 days' written notice. (b) For material breach: if the defaulting party has not cured the breach thirty (30) days after being notified of it."),
            ("en", "This Agreement may be brought to an end by {s} or by {c}, without giving reasons, on thirty (30) days' prior written notice; a party in material breach shall first be allowed thirty days to put matters right."),
            ("hi", "दोनों में से कोई भी पक्ष तीस दिन की लिखित सूचना देकर बिना कारण यह करार समाप्त कर सकता है। गंभीर उल्लंघन की स्थिति में सुधार के लिए तीस दिन दिए जाएंगे।"),
            ("hi-en", "Dono mein se koi bhi party 30 days ka written notice dekar Agreement khatam kar sakti hai, aur material breach mein pehle 30 days ka cure period milega."),
        ],
        "validation": [
            ("en", "{c} and {s} each have the right to walk away from this Agreement on thirty days' written notice. Termination for a serious breach takes effect only if thirty days pass after notice and the breach continues."),
        ],
        "heldout": [
            ("en", "A thirty-day written notice from either side is enough to close this Agreement, no reason being needed. Where the ground is material breach, the party at fault has thirty days from notice to cure it."),
            ("en", "Exit rights are mutual: each party may terminate at will on 30 days' notice in writing, or for an uncured material breach once the 30-day remedy window has expired."),
            ("hi", "कोई भी पक्षकार लिखित रूप में तीस दिन पहले बताकर अनुबंध से बाहर निकल सकता है, और गंभीर चूक सुधारने हेतु भी तीस दिन का समय मिलेगा।"),
            ("hi-en", "Contract se exit karne ke liye kisi bhi side ko tees din pehle likhit notice dena hoga; badi galti hone par theek karne ke liye tees din milenge."),
        ],
    },
    ("ip_ownership", "accept"): {
        "train": [
            ("en", "All work product that {s} creates specifically for {c} under this Agreement belongs to {c}. {s} keeps its pre-existing tools and may go on using general know-how."),
            ("en", "Title to every deliverable prepared for {c} passes to {c}. Materials {s} owned before the Effective Date stay with {s}, which grants {c} a licence to use them as part of the deliverables."),
            ("en", "OWNERSHIP. {c} owns the custom software, designs and reports made for it. {s} retains background technology and generic skills and methods, but no ownership of {c}-specific work."),
            ("hi", "ग्राहक के लिए विशेष रूप से बनाए गए सभी कार्य-उत्पाद ग्राहक की संपत्ति होंगे। आपूर्तिकर्ता की पहले से मौजूद सामग्री उसी के पास रहेगी।"),
            ("hi-en", "Customer ke liye specially banaya gaya saara work product Customer ka hoga. Supplier apne purane tools aur general know-how apne paas rakhega."),
        ],
        "validation": [
            ("en", "The bespoke deliverables become {c}'s property on payment, while {s}'s earlier materials and general expertise remain its own."),
        ],
        "heldout": [
            ("en", "Everything {s} develops to {c}'s order under a Statement of Work shall be owned by {c} from the date it is paid for. Libraries and methods {s} already had are carved out and merely licensed."),
            ("en", "{s} hereby assigns to {c} the rights in the reports, code and artwork produced for {c} in this engagement, excluding {s}'s pre-existing materials and reusable general knowledge."),
            ("hi", "इस परियोजना में ग्राहक के आदेश पर तैयार कोड, रिपोर्ट और डिज़ाइन का स्वामी ग्राहक होगा, किंतु आपूर्तिकर्ता के पुराने उपकरण आपूर्तिकर्ता के ही रहेंगे।"),
            ("hi-en", "Is project mein Customer ke order par bana code aur design Customer own karega, lekin Supplier ki pehle se bani libraries Supplier ki hi rahengi."),
        ],
    },
    ("indemnity", "accept"): {
        "train": [
            ("en", "Each party will indemnify the other against third-party claims to the extent they result from its own breach of this Agreement or its negligence. No party is indemnified for its own negligence."),
            ("en", "MUTUAL INDEMNITY. {s} indemnifies {c}, and {c} indemnifies {s}, for claims brought by third parties because of the indemnifying party's negligence or breach, but not where the party seeking indemnity was itself at fault."),
            ("en", "The parties shall hold each other harmless from third-party claims caused by their respective breach or negligent acts, reduced to the extent the other party's own negligence contributed."),
            ("hi", "दोनों पक्ष अपने-अपने उल्लंघन या लापरवाही से उत्पन्न तीसरे पक्ष के दावों से एक-दूसरे को क्षतिपूर्ति देंगे। अपनी स्वयं की लापरवाही के लिए किसी को क्षतिपूर्ति नहीं मिलेगी।"),
            ("hi-en", "Dono parties ek doosre ko un third-party claims se indemnify karengi jo unke apne breach ya negligence se aaye hon; apni khud ki negligence ke liye indemnity nahi milegi."),
        ],
        "validation": [
            ("en", "If a third party sues because one party was negligent or broke this Agreement, that party shall indemnify the other. The same obligation binds both parties, and it does not extend to the other's own fault."),
        ],
        "heldout": [
            ("en", "{s} and {c} give one another the same indemnity: cover for outside claims arising from the giver's breach or carelessness, and nothing for harm the receiver brought on itself."),
            ("en", "An indemnifying party shall meet third-party claims against the other party only in so far as its own breach or negligence caused them. This clause applies reciprocally and excludes the indemnified party's negligence or misconduct."),
            ("hi", "जिस पक्ष की चूक या उपेक्षा से कोई बाहरी व्यक्ति दावा करेगा, वही पक्ष दूसरे की भरपाई करेगा; यह दायित्व दोनों पर समान है और दूसरे की अपनी गलती पर लागू नहीं है।"),
            ("hi-en", "Jis party ki laparwahi ya breach se bahar ka koi claim aata hai wahi doosri party ko compensate karegi, yeh rule dono par barabar lagu hai aur apni galti cover nahi hoti."),
        ],
    },
    # The dataset's own examples of this cell are near-copies of a test row, so
    # the build drops them from training.
    ("dispute_resolution", "accept"): {
        "train": [
            ("en", "Disputes shall be settled by arbitration under the Arbitration and Conciliation Act, 1996 before one neutral arbitrator agreed by both parties. The seat of arbitration is {city}, India."),
            ("en", "ARBITRATION. A dispute the parties cannot settle within thirty days goes to an independent sole arbitrator under the 1996 Act. Seat and venue: {city}. Indian law governs this Agreement."),
            ("en", "All differences shall be finally decided by three impartial arbitrators, each party naming one and those two naming the third, with the seat at {city} and the Arbitration and Conciliation Act, 1996 applying."),
            ("hi", "सभी विवाद मध्यस्थता और सुलह अधिनियम, 1996 के अधीन, दोनों पक्षों की सहमति से नियुक्त निष्पक्ष मध्यस्थ द्वारा मुंबई, भारत में सुलझाए जाएंगे।"),
            ("hi-en", "Koi bhi dispute Arbitration and Conciliation Act, 1996 ke under ek neutral arbitrator decide karega jise dono parties milkar chunengi, aur seat Mumbai, India hogi."),
        ],
        "validation": [
            ("en", "Any controversy between {s} and {c} is to be arbitrated in {city}, which is the seat, by a neutral arbitrator chosen jointly, and the 1996 Arbitration and Conciliation Act applies."),
        ],
        "heldout": [
            ("en", "The parties choose arbitration seated in {city} for every dispute under this Agreement. An arbitral institution in India shall appoint the arbitrator, who must be independent of both sides, and the Arbitration and Conciliation Act, 1996 shall apply."),
            ("en", "If talks fail, either side may refer the matter to a jointly selected, unbiased arbitrator sitting at {city} in India in accordance with the Arbitration and Conciliation Act, 1996."),
            ("hi", "मतभेद होने पर मामला नई दिल्ली में बैठने वाले, दोनों पक्षों से स्वतंत्र मध्यस्थ को 1996 के मध्यस्थता अधिनियम के अनुसार सौंपा जाएगा।"),
            ("hi-en", "Jhagda hone par case Delhi seated arbitration mein jayega, jahan 1996 ke Act ke hisaab se dono taraf se independent arbitrator faisla karega."),
        ],
    },
}

# One clause, two topics. These teach the clause-type step only, with half the
# answer on each type, so a model does not learn that one type always wins.
# split -> [(language, (first type, second type), wording)].
PAY, LIAB, IND = "payment", "liability", "indemnity"
END, DATA, IPR = "termination", "data_protection", "intellectual_property"
DISP, WORK = "dispute_resolution", "work_restraint"
MIXED: dict[str, list[tuple[str, tuple[str, str], str]]] = {
    "train": [
        ("en", (PAY, LIAB), "{c} will settle correct invoices {ok_days} days after they arrive. Neither side can recover from the other more than the fees paid over the past year."),
        ("en", (LIAB, PAY), "Damages payable by {s} are capped at one year of fees, and {c} may not hold back undisputed bills while a damages claim is pending."),
        ("en", (END, PAY), "On termination for any reason, {s} shall raise a final bill for work completed, which {c} shall clear in {ok_days} days."),
        ("en", (PAY, END), "Should any bill stay unpaid {late_days} days past its due date, {s} may bring this Agreement to an end by a written notice of ten days."),
        ("en", (IND, LIAB), "{s} shall indemnify {c} for outside claims caused by its negligence. The amount recoverable under this indemnity is limited to {multiple} times the annual charges."),
        ("en", (LIAB, IND), "The ceiling on liability does not restrict a party's duty to hold the other harmless from claims made by third parties for bodily injury."),
        ("en", (DATA, LIAB), "{s} must protect the personal data it holds for {c}. For a leak of that data, {s} is liable for direct losses up to {multiple} times the yearly fee."),
        ("en", (DATA, IND), "{s} shall handle customer records in line with the DPDP Act, 2023 and shall indemnify {c} against penalties and claims from individuals if it fails to do so."),
        ("en", (IPR, END), "If this Agreement ends early, ownership of every finished and half-finished work product moves to {c}, and {s} hands over the source files at once."),
        ("en", (IPR, PAY), "Copyright in the designs stays with {s} until {c} has cleared all invoices for them; it then vests in {c} without any further document."),
        ("en", (DISP, END), "A party wishing to terminate for breach must first refer the disagreement to arbitration in {city}; the contract keeps running until the arbitrator rules."),
        ("en", (DISP, PAY), "Quarrels over an invoice go to a sole arbitrator sitting in {city}. Meanwhile {c} pays the portion it accepts by the normal due date."),
        ("en", (WORK, END), "The Consultant may resign on one month's notice. For twelve months from the last working day, the Consultant shall not approach the Company's clients."),
        ("en", (WORK, IPR), "The Employee assigns to the Company all inventions made at work, and during employment shall not take up any job with a rival business."),
        ("en", (IND, DISP), "Any claim for indemnity that the parties cannot agree within a month shall be decided by arbitration seated in {city} under the 1996 Act."),
        ("en", (END, DATA), "When the services stop, {s} shall wipe the personal data of {c}'s users from its systems, and either party may insist on such an exit by a month's prior notice."),
        ("en", (LIAB, DISP), "The arbitral tribunal, seated in {city}, has no power to award indirect or punitive damages, nor any sum above the fees paid in the past twelve months."),
        ("en", (DATA, DISP), "Complaints by individuals about use of their personal data go first to {s}'s grievance officer. What remains unresolved between {s} and {c} is referred to the courts at {city}."),
        ("en", (IND, END), "{c} may cancel this Agreement straight away if {s} fails to honour its obligation to indemnify {c} against third-party suits."),
        ("en", (WORK, LIAB), "A Consultant who works for a competitor while engaged here shall be liable to the Company for the loss that follows, limited to six months' retainer."),
        ("hi", (PAY, END), "यदि ग्राहक साठ दिनों तक बकाया बिल नहीं चुकाता, तो आपूर्तिकर्ता पंद्रह दिन की सूचना देकर यह करार समाप्त कर सकता है।"),
        ("hi", (DATA, LIAB), "आपूर्तिकर्ता ग्राहक के व्यक्तिगत डेटा को सुरक्षित रखेगा और डेटा लीक होने पर उसकी देयता एक वर्ष की फीस तक सीमित होगी।"),
        ("hi-en", (LIAB, PAY), "Supplier ki total liability ek saal ki fees tak limited hai, aur Customer ko har sahi invoice 30 days mein pay karna hoga."),
        ("hi-en", (END, IPR), "Agreement terminate hone par saara banaya hua code Customer ka ho jayega aur Supplier uski copy apne paas nahi rakhega."),
    ],
    "validation": [
        ("en", (PAY, LIAB), "Fees are due by the {ok_days} day mark after billing; the most {s} can ever owe {c} for poor service is a refund of those fees."),
        ("en", (END, PAY), "Cancelling before the first anniversary obliges {c} to pay a break charge of two monthly instalments with its last bill."),
        ("en", (IND, LIAB), "Apart from its promise to indemnify {c} for claims by outsiders, {s} accepts no liability above the contract price."),
        ("en", (DATA, END), "A serious personal data breach entitles {c} to end the engagement immediately and to have all its data deleted."),
        ("en", (IPR, IND), "{s} promises that the software is its own work and will defend and compensate {c} if somebody else claims rights in it."),
        ("en", (DISP, LIAB), "The courts at {city} alone may hear claims for damages, and no court may award loss of profit."),
        ("en", (WORK, PAY), "While the Consultant refrains from serving competitors during the engagement, the Company shall pay an exclusivity fee with each monthly invoice."),
        ("hi-en", (END, DISP), "Termination sahi thi ya nahi, iska faisla Mumbai seated arbitration mein hoga, aur notice period tees din ka rahega."),
    ],
    "heldout": [
        ("en", (PAY, LIAB), "Money owed for accepted milestones is transferred inside {ok_days} days. {c}'s remedy for defects is confined to a credit of no more than the milestone price."),
        ("en", (END, PAY), "Where {c} walks away mid-project, it reimburses {s} for committed costs and pays outstanding bills before the exit date."),
        ("en", (LIAB, IND), "Each party covers the other for suits by strangers to the contract arising from its fault, yet its overall exposure, that cover included, stops at the yearly contract value."),
        ("en", (DATA, LIAB), "Losing or exposing personal information makes {s} answerable for {c}'s notification and recovery costs, though not for lost business."),
        ("en", (IPR, END), "The licence to use {s}'s platform dies with this Agreement, whichever side ends it, while reports already delivered remain {c}'s property."),
        ("en", (DISP, END), "Before serving a notice to quit, the parties shall mediate for three weeks at {city}, and only an arbitrator may decide whether the notice was good."),
        ("en", (IPR, PAY), "Royalties for use of {s}'s patented method fall due every quarter, and title to the method never leaves {s}."),
        ("en", (WORK, END), "Leaving on less than eight weeks' notice extends the Employee's promise not to poach colleagues by a further three months."),
        ("en", (DATA, IPR), "Insights drawn from anonymised personal data belong to {s}; the underlying personal data may be used for no purpose besides the service."),
        ("en", (IND, PAY), "Sums due to {c} under the indemnity in this Agreement may be credited against the following month's invoice."),
        ("hi", (LIAB, PAY), "विलंब से भुगतान पर ग्राहक केवल तय ब्याज देगा, और किसी भी पक्ष पर कुल फीस से अधिक हर्जाने का दायित्व नहीं आएगा।"),
        ("hi", (DISP, END), "करार रद्द करने से जुड़ा कोई भी मतभेद चेन्नई में बैठने वाले मध्यस्थ के सामने रखा जाएगा और रद्द करने हेतु एक माह पूर्व बताना होगा।"),
        ("hi-en", (DATA, END), "Kaam khatam hone par Supplier ko saara personal data delete karna hoga, aur data misuse hua to Customer usi din contract cancel kar sakta hai."),
    ],
}
MIXED_FILLS = {"train": 2, "validation": 1, "heldout": 1}

# A clause that already is the playbook's own wording must be accepted. Only the
# cells above use it, and only for training.
FALLBACK_CELLS = tuple(rule for rule, decision in CELLS if decision == "accept")

FILLS = {"train": 3, "validation": 1, "heldout": 1}


@dataclass(frozen=True)
class Clause:
    template: str
    source: str
    split: str
    rule: str | None
    decision: str | None
    language: str
    text: str
    # Set for a two-topic clause; otherwise the rule gives the type.
    types: tuple[str, ...] = ()


def fill(wording: str, template: str, count: int, seed: int) -> list[str]:
    """Up to `count` different versions of a wording."""
    rng = random.Random(f"{seed}:{template}")
    roles = rng.sample(ROLES, len(ROLES))
    texts: dict[str, None] = {}
    for index in range(count):
        values = {name: rng.choice(options) for name, options in SLOTS.items()}
        values["s"], values["c"] = roles[index % len(roles)]
        texts[wording.format(**values)] = None
    return list(texts)


def clauses(pb: dict, seed: int = 0) -> list[Clause]:
    """Every synthetic clause. The same seed always gives the same list."""
    out: list[Clause] = []
    for (rule, decision), splits in CELLS.items():
        for split, wordings in splits.items():
            for index, (language, wording) in enumerate(wordings):
                template = f"syn.{rule}.{decision}.{split}.{index}"
                for text in fill(wording, template, FILLS[split], seed):
                    out.append(Clause(template, "synthetic", split, rule, decision, language, text))
    for split, wordings in MIXED.items():
        for index, (language, types, wording) in enumerate(wordings):
            template = f"syn.mixed.{'+'.join(types)}.{split}.{index}"
            for text in fill(wording, template, MIXED_FILLS[split], seed):
                out.append(
                    Clause(template, "synthetic", split, None, None, language, text, types)
                )
    for item in pb["rules"]:
        if item["id"] in FALLBACK_CELLS:
            for language, text in item["fallback"].items():
                out.append(
                    Clause(
                        f"fallback.{item['id']}.{language}",
                        "playbook_fallback",
                        "train",
                        item["id"],
                        "accept",
                        language,
                        text,
                    )
                )
    return out
