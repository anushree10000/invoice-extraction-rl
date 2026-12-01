"""Target schema for invoice extraction and the prompt that asks for it."""

FIELDS = ["vendor", "invoice_number", "invoice_date", "currency", "subtotal", "tax", "total"]
NUMERIC = {"subtotal", "tax", "total"}

SYSTEM_PROMPT = (
    "You extract fields from invoices. Reply with one JSON object and nothing else. "
    "Keys: vendor, invoice_number, invoice_date (YYYY-MM-DD), currency (ISO code), "
    "subtotal, tax, total (numbers, no currency symbols)."
)


def build_messages(invoice_text: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Invoice:\n{invoice_text}"},
    ]
