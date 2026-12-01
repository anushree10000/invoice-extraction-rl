"""Generate a synthetic invoice-extraction dataset with verified ground truth.

Each example is an invoice rendered from one of several layouts (varied date
formats, currency styles and noise) plus the gold JSON. Totals are always
consistent (subtotal + tax == total), so a program can check model output.

Usage: python data/make_dataset.py --n 1200 --seed 7 --out data/
"""
import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

VENDORS = [
    "Sunrise Power Traders", "Kaveri Grid Services", "BluePeak Energy LLP", "Northwind Utilities",
    "Coastal Solar Pvt Ltd", "Metro Data Centre Supplies", "GreenLeaf Wind Co", "Apex Cooling Systems",
    "Deccan Transformers", "Indus Fuel Logistics", "Harbor Battery Storage", "Vertex Electricals",
]
ITEMS = [
    "Grid energy (kWh)", "Solar PPA energy (kWh)", "Demand charge (kVA)", "Transmission charge",
    "UPS maintenance", "Diesel generator fuel (L)", "Battery storage lease", "Meter rental",
    "Cooling plant service", "Renewable energy certificate",
]
CURRENCIES = {"INR": ["Rs.", "INR ", "₹"], "USD": ["$", "USD "], "SGD": ["S$", "SGD "]}
DATE_FORMATS = ["%d/%m/%Y", "%Y-%m-%d", "%d %b %Y", "%b %d, %Y", "%d-%m-%Y"]
TAX_RATES = [0.05, 0.09, 0.12, 0.18]


def money(x: float, sym: str, rng: random.Random) -> str:
    s = f"{x:,.2f}" if rng.random() < 0.7 else f"{x:.2f}"
    return f"{sym}{s}"


def make_example(rng: random.Random) -> dict:
    vendor = rng.choice(VENDORS)
    inv_no = f"{rng.choice(['INV', 'BILL', 'SE', 'TX'])}-{rng.randint(2024, 2026)}-{rng.randint(100, 99999):05d}"
    d = date(2024, 1, 1) + timedelta(days=rng.randint(0, 1000))
    currency = rng.choice(list(CURRENCIES))
    sym = rng.choice(CURRENCIES[currency])
    lines = []
    for _ in range(rng.randint(1, 5)):
        qty = rng.randint(1, 500)
        price = round(rng.uniform(2, 4000), 2)
        lines.append((rng.choice(ITEMS), qty, price, round(qty * price, 2)))
    subtotal = round(sum(l[3] for l in lines), 2)
    rate = rng.choice(TAX_RATES)
    tax = round(subtotal * rate, 2)
    total = round(subtotal + tax, 2)
    date_str = d.strftime(rng.choice(DATE_FORMATS))

    layout = rng.randint(0, 2)
    body = []
    if layout == 0:
        body += [vendor.upper(), f"Tax Invoice No: {inv_no}", f"Date: {date_str}", ""]
        body += [f"{n} | qty {q} | @ {money(p, sym, rng)} | {money(a, sym, rng)}" for n, q, p, a in lines]
        body += ["", f"Subtotal: {money(subtotal, sym, rng)}", f"GST/Tax @ {int(rate*100)}%: {money(tax, sym, rng)}",
                 f"TOTAL DUE: {money(total, sym, rng)}"]
    elif layout == 1:
        body += [f"Bill from {vendor}", f"Invoice #{inv_no} issued {date_str}"]
        body += [f"- {q} x {n} = {money(a, sym, rng)}" for n, q, p, a in lines]
        body += [f"Net amount {money(subtotal, sym, rng)}; tax {money(tax, sym, rng)}; "
                 f"amount payable {money(total, sym, rng)} ({currency})"]
    else:
        body += [f"Supplier: {vendor}", f"Ref: {inv_no}", f"Invoice date {date_str}", f"Currency: {currency}"]
        body += [f"{n:<32}{money(a, sym, rng):>16}" for n, q, p, a in lines]
        body += [f"{'Sub-total':<32}{money(subtotal, sym, rng):>16}",
                 f"{'Tax':<32}{money(tax, sym, rng):>16}",
                 f"{'Grand total':<32}{money(total, sym, rng):>16}"]
    if rng.random() < 0.3:  # noise: footer text that contains other numbers
        body.append(f"Bank a/c ending {rng.randint(1000, 9999)}. Pay within {rng.choice([7, 15, 30])} days.")

    gold = {"vendor": vendor, "invoice_number": inv_no, "invoice_date": d.isoformat(),
            "currency": currency, "subtotal": subtotal, "tax": tax, "total": total}
    return {"invoice": "\n".join(body), "gold": json.dumps(gold)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [make_example(rng) for _ in range(a.n)]
    n_test = max(1, a.n // 6)
    n_val = max(1, a.n // 12)
    splits = {"test": rows[:n_test], "val": rows[n_test:n_test + n_val], "train": rows[n_test + n_val:]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(rs)} rows")


if __name__ == "__main__":
    main()
