"""Generates the synthetic eval set: 16 fictional SaaS contracts + gold.json.

Fully deterministic (no RNG, no LLM call) -- each contract is assembled from a
fixed library of clause-text variants, and the gold label for each clause is the
exact structured data used to render that variant's text. Gold labels are
therefore correct by construction, not hand-transcribed. Re-running this script
reproduces byte-identical output, which is what "fixed seed set" means here: the
seed is the variant-assignment table below, not a random seed.

Run with: python -m eval.generate_eval_set
"""

from __future__ import annotations

import json
from pathlib import Path

GOLD_DIR = Path(__file__).resolve().parent / "gold"

VENDORS = [
    "Nimbus Cloudworks", "Fernwood Analytics", "Qubit Logistics", "BrightLedger",
    "Pixelforge Studios", "Northstar DataCo", "Vertex Robotics", "CrestLine Security",
    "Hearthstone CRM", "Aurora Fintech", "Driftwood Media", "Solace Health Systems",
    "Granite Compliance", "Lumen Workspace", "Cobalt Mesh Networks", "Ember Analytics",
]
CUSTOMERS = [
    "Riverton Retail Group", "Maple & Co.", "Sunset Manufacturing", "Keystone Logistics",
    "Harborview Hospitality", "Bramblewood Foods", "Ironclad Insurance", "Willowdale Schools",
    "Pacific Rim Freight", "Candlewick Toys", "Oakhollow Clinics", "Driftstone Capital",
    "Meridian Apparel", "Thistle & Vine Events", "Copperline Utilities", "Brightwell Publishing",
]

N_CONTRACTS = 16


# -- Clause variant library -------------------------------------------------------
# Each entry: variant_key -> (heading, body_text_or_None, gold_fields_dict)
# body_text is None for the "missing" variant (section omitted from the contract).

PAYMENT_VARIANTS = {
    "meets": (
        "Payment Terms",
        "Customer shall pay all invoiced fees within thirty (30) days of the invoice "
        "date (\"Net 30\"). Any amount not paid when due shall accrue a late fee of "
        "1.5% per month on the outstanding balance.",
        {"found": True, "net_days": 30, "late_fee_pct_per_month": 1.5},
    ),
    "net60": (
        "Payment Terms",
        "Customer shall pay all invoiced fees within sixty (60) days of the invoice "
        "date (\"Net 60\"). Any amount not paid when due shall accrue a late fee of "
        "1.5% per month on the outstanding balance.",
        {"found": True, "net_days": 60, "late_fee_pct_per_month": 1.5},
    ),
    "high_fee": (
        "Payment Terms",
        "Customer shall pay all invoiced fees within thirty (30) days of the invoice "
        "date (\"Net 30\"). Any amount not paid when due shall accrue a late fee of "
        "5% per month on the outstanding balance.",
        {"found": True, "net_days": 30, "late_fee_pct_per_month": 5.0},
    ),
    "missing": ("Payment Terms", None, {"found": False}),
}

TERMINATION_VARIANTS = {
    "meets": (
        "Termination",
        "Either party may terminate this Agreement for convenience upon thirty (30) "
        "days' prior written notice. Either party may also terminate for material "
        "breach if such breach remains uncured thirty (30) days after written notice "
        "of the breach.",
        {"found": True, "cure_period_days": 30, "convenience_notice_days": 30},
    ),
    "short_cure": (
        "Termination",
        "Either party may terminate for material breach if such breach remains "
        "uncured ten (10) days after written notice of the breach. Either party may "
        "terminate for convenience upon thirty (30) days' prior written notice.",
        {"found": True, "cure_period_days": 10, "convenience_notice_days": 30},
    ),
    "no_convenience": (
        "Termination",
        "Either party may terminate for material breach if such breach remains "
        "uncured thirty (30) days after written notice of the breach. Neither party "
        "may terminate this Agreement for convenience during the Term.",
        {"found": True, "cure_period_days": 30, "convenience_notice_days": None},
    ),
    "missing": ("Termination", None, {"found": False}),
}

LIABILITY_VARIANTS = {
    "meets": (
        "Limitation of Liability",
        "EACH PARTY'S AGGREGATE LIABILITY ARISING OUT OF THIS AGREEMENT SHALL NOT "
        "EXCEED THE FEES PAID OR PAYABLE BY CUSTOMER IN THE TWELVE (12) MONTHS "
        "PRECEDING THE CLAIM. THIS LIMITATION APPLIES EQUALLY TO BOTH PARTIES.",
        {"found": True, "cap_months": 12, "cap_multiple": 1.0, "mutual": True},
    ),
    "short_window": (
        "Limitation of Liability",
        "EACH PARTY'S AGGREGATE LIABILITY ARISING OUT OF THIS AGREEMENT SHALL NOT "
        "EXCEED THE FEES PAID OR PAYABLE BY CUSTOMER IN THE SIX (6) MONTHS PRECEDING "
        "THE CLAIM. THIS LIMITATION APPLIES EQUALLY TO BOTH PARTIES.",
        {"found": True, "cap_months": 6, "cap_multiple": 1.0, "mutual": True},
    ),
    "one_sided": (
        "Limitation of Liability",
        "VENDOR'S AGGREGATE LIABILITY ARISING OUT OF THIS AGREEMENT SHALL NOT EXCEED "
        "THE FEES PAID BY CUSTOMER IN THE TWELVE (12) MONTHS PRECEDING THE CLAIM. "
        "CUSTOMER'S LIABILITY TO VENDOR SHALL REMAIN UNCAPPED.",
        {"found": True, "cap_months": 12, "cap_multiple": 1.0, "mutual": False},
    ),
    "missing": ("Limitation of Liability", None, {"found": False}),
}

INDEMNIFICATION_VARIANTS = {
    "meets": (
        "Indemnification",
        "Each party shall indemnify, defend, and hold harmless the other party from "
        "and against any third-party claims arising from its breach of this Agreement "
        "or infringement of intellectual property rights. This obligation is mutual.",
        {"found": True, "mutual": True},
    ),
    "one_sided": (
        "Indemnification",
        "Customer shall indemnify, defend, and hold harmless Vendor from and against "
        "any third-party claims arising from Customer's use of the Service. Vendor "
        "has no corresponding indemnification obligation to Customer.",
        {"found": True, "mutual": False},
    ),
    "missing": ("Indemnification", None, {"found": False}),
}

CONFIDENTIALITY_VARIANTS = {
    "meets": (
        "Confidentiality",
        "Each party shall protect the other's Confidential Information using no less "
        "than reasonable care. These confidentiality obligations shall survive "
        "termination or expiration of this Agreement.",
        {"found": True, "survives_termination": True},
    ),
    "no_survival": (
        "Confidentiality",
        "Each party shall protect the other's Confidential Information using no less "
        "than reasonable care during the Term. These obligations terminate "
        "automatically upon expiration or termination of this Agreement.",
        {"found": True, "survives_termination": False},
    ),
    "missing": ("Confidentiality", None, {"found": False}),
}

GOVERNING_LAW_VARIANTS = {
    "meets": (
        "Governing Law",
        "This Agreement shall be governed by the laws of the State of Delaware, "
        "without regard to its conflict of laws principles.",
        {"found": True, "jurisdiction": "Delaware"},
    ),
    "unusual": (
        "Governing Law",
        "This Agreement shall be governed by the laws of the Republic of Elbonia, "
        "without regard to its conflict of laws principles.",
        {"found": True, "jurisdiction": "Elbonia"},
    ),
    "missing": ("Governing Law", None, {"found": False}),
}

RENEWAL_VARIANTS = {
    "meets": (
        "Renewal",
        "This Agreement automatically renews for successive twelve (12) month terms "
        "unless either party provides written notice of non-renewal at least sixty "
        "(60) days before the end of the then-current term.",
        {"found": True, "renewal_term_months": 12, "opt_out_notice_days": 60},
    ),
    "long_term": (
        "Renewal",
        "This Agreement automatically renews for successive twenty-four (24) month "
        "terms unless either party provides written notice of non-renewal at least "
        "sixty (60) days before the end of the then-current term.",
        {"found": True, "renewal_term_months": 24, "opt_out_notice_days": 60},
    ),
    "long_optout": (
        "Renewal",
        "This Agreement automatically renews for successive twelve (12) month terms "
        "unless either party provides written notice of non-renewal at least one "
        "hundred eighty (180) days before the end of the then-current term.",
        {"found": True, "renewal_term_months": 12, "opt_out_notice_days": 180},
    ),
    "missing": ("Renewal", None, {"found": False}),
}

IP_VARIANTS = {
    "meets": (
        "Intellectual Property",
        "Each party retains all right, title, and interest in its pre-existing "
        "intellectual property. Vendor grants Customer a limited, non-exclusive "
        "license to use the Service during the Term. No ownership is transferred.",
        {"found": True, "assignment_scope": "limited"},
    ),
    "full_assignment": (
        "Intellectual Property",
        "All intellectual property rights in any work product, customization, or "
        "configuration created under this Agreement, including Vendor's pre-existing "
        "IP incorporated therein, are hereby fully assigned to and owned exclusively "
        "by Customer.",
        {"found": True, "assignment_scope": "full"},
    ),
    "missing": ("Intellectual Property", None, {"found": False}),
}

CLAUSE_LIBRARY = {
    "payment_terms": PAYMENT_VARIANTS,
    "termination": TERMINATION_VARIANTS,
    "liability_cap": LIABILITY_VARIANTS,
    "indemnification": INDEMNIFICATION_VARIANTS,
    "confidentiality": CONFIDENTIALITY_VARIANTS,
    "governing_law": GOVERNING_LAW_VARIANTS,
    "auto_renewal": RENEWAL_VARIANTS,
    "ip_assignment": IP_VARIANTS,
}

# Deterministic variant assignment: for contract i (0-indexed), clause_type ct picks
# variant index (i + OFFSET[ct]) % len(variants). Step is always 1 -- using any
# STEP that shares a common factor with a clause type's own variant count collapses
# the rotation to a single repeated variant (e.g. STEP=3 with 3 variants is constant
# for every i), so OFFSET alone -- one per clause type, to decorrelate which
# contract index lands on which variant across types -- is both simpler and correct.
OFFSET = {
    "payment_terms": 0, "termination": 1, "liability_cap": 2, "indemnification": 3,
    "confidentiality": 4, "governing_law": 5, "auto_renewal": 6, "ip_assignment": 7,
}


def _variant_for(contract_idx: int, clause_type: str) -> str:
    variants = list(CLAUSE_LIBRARY[clause_type].keys())
    idx = (contract_idx + OFFSET[clause_type]) % len(variants)
    return variants[idx]


def build_contract(contract_idx: int) -> tuple[str, dict]:
    vendor = VENDORS[contract_idx]
    customer = CUSTOMERS[contract_idx]
    contract_id = f"contract_{contract_idx + 1:02d}"

    lines = [
        f"MASTER SERVICES AGREEMENT",
        "",
        f"This Master Services Agreement (\"Agreement\") is entered into between "
        f"{vendor} (\"Vendor\") and {customer} (\"Customer\"), collectively the \"Parties\".",
        "",
        "1. SERVICES. Vendor shall provide Customer with access to its software "
        "platform and related support services as described in one or more order "
        "forms referencing this Agreement.",
        "",
    ]

    gold_clauses: dict[str, dict] = {}
    section_num = 2
    for clause_type, variants in CLAUSE_LIBRARY.items():
        variant_key = _variant_for(contract_idx, clause_type)
        heading, body, gold_fields = variants[variant_key]
        gold_fields = dict(gold_fields)
        gold_fields["clause_type"] = clause_type
        gold_fields["_variant"] = variant_key
        gold_clauses[clause_type] = gold_fields

        if body is not None:
            lines.append(f"{section_num}. {heading.upper()}.")
            lines.append(body)
            lines.append("")
            section_num += 1

    lines.append(
        f"IN WITNESS WHEREOF, the Parties have executed this Agreement as of the "
        f"Effective Date set forth in the applicable order form.\n\n{vendor} (Vendor)\n"
        f"{customer} (Customer)"
    )

    return "\n".join(lines), {
        "contract_id": contract_id,
        "vendor": vendor,
        "customer": customer,
        "clauses": gold_clauses,
    }


def main() -> None:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    gold: dict[str, dict] = {}

    for i in range(N_CONTRACTS):
        text, record = build_contract(i)
        contract_id = record["contract_id"]
        (GOLD_DIR / f"{contract_id}.txt").write_text(text)
        gold[contract_id] = record

    (GOLD_DIR / "gold.json").write_text(json.dumps(gold, indent=2))
    print(f"wrote {N_CONTRACTS} contracts + gold.json to {GOLD_DIR}")


if __name__ == "__main__":
    main()
