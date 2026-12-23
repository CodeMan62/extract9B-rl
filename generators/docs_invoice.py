"""Synthetic GST tax-invoice extraction data (pure Python, exact computed GT).

Mimics the *style* of the practice `image` config (OCR'd GST invoices) without copying any practice row:
header facts (invoice/PO/e-way/superseded numbers, parties, GSTINs, place of supply, terms) + computed
"analysis" figures over the line items (counts, sums by GST rate, discount, credit days, extremes).

Layouts (train): classic_gst, modern, ledger_long, kv_block, ocr_flat;
  v3: einvoice_irn, thermal_retail, services_tds, credit_note, export_lut, two_col_ocr.  Held-out (dev only): itemized_blocks.

  python generators/docs_invoice.py --n 2500 --seed 1 --out inv_v1 --split train
  python generators/docs_invoice.py --n 150 --seed 1 --out inv_dev --split dev
  python generators/docs_invoice.py --n 5000 --seed 3302 --out inv_v3 --split train --layouts einvoice_irn,thermal_retail,services_tds,credit_note,export_lut,two_col_ocr
  (--layouts: comma list of train layouts to rotate through; default = all train layouts)
"""
import argparse
import datetime as dt
import json
import random
import re
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import docgen  # noqa: E402
from common.docgen import Field, inr, r2, MONTHS  # noqa: E402

NUM = " Give a JSON number without currency symbols, units or thousands separators."
INT = " Give a JSON integer."

# ----------------------------------------------------------------- shared record helper (also used by statements)
def _snake(k):
    return re.sub(r"([A-Z])", r"_\1", k).lower()


def _finalize(schema, gt, obj_desc, enums, nullable):
    """Add practice-style schema details: required + additionalProperties:false everywhere, object descriptions,
    enums on selected leaves, nullable objects (GT None when every leaf is None)."""
    props = schema.get("properties", {})
    for k, v in props.items():
        sk = _snake(k)
        if v.get("type") == "object":
            base = sk
            if base in nullable:
                v["type"] = ["object", "null"]
                v["description"] = nullable[base]
            elif base in obj_desc:
                v["description"] = obj_desc[base]
            _finalize(v, gt.get(k) or {}, obj_desc, enums, nullable)
            if base in nullable and isinstance(gt.get(k), dict) and all(x is None for x in gt[k].values()):
                gt[k] = None
            # reorder so "type"/"description" come first
            items = {kk: v.pop(kk) for kk in ["type", "description", "properties", "required", "additionalProperties"] if kk in v}
            v.update(items)
        else:
            if sk in enums:
                v["enum"] = list(enums[sk]) + [None]
    schema["required"] = list(props.keys())
    schema["additionalProperties"] = False


def _intify(x):
    if isinstance(x, dict):
        return {k: _intify(v) for k, v in x.items()}
    if isinstance(x, float) and x == int(x):
        return int(x)
    return x


def build_record(rid, context, question, fields, tags, rng, obj_desc, enums=None, nullable=None):
    enums = enums or {}
    nullable = nullable or {}
    orig = docgen.make_schema_and_gt

    def patched(fs, rg, style=None, group_mode=None):
        schema, gt = orig(fs, rg, style, group_mode)
        P = schema["properties"]
        # docgen may pair snake leaves with a camel group name; keep one naming style per record
        if "computedFigures" in P and any("_" in k for k in P["computedFigures"]["properties"]):
            schema["properties"] = {("computed_figures" if k == "computedFigures" else k): v for k, v in P.items()}
            gt = {("computed_figures" if k == "computedFigures" else k): v for k, v in gt.items()}
        if any(k.startswith("computedFigures_") for k in schema["properties"]):
            ren = lambda k: "computed_figures_" + k[len("computedFigures_"):] if k.startswith("computedFigures_") else k  # noqa: E731
            schema["properties"] = {ren(k): v for k, v in schema["properties"].items()}
            gt = {ren(k): v for k, v in gt.items()}
        _finalize(schema, gt, obj_desc, enums, nullable)
        return schema, _intify(gt)

    docgen.make_schema_and_gt = patched
    try:
        return docgen.make_record(rid, context, question, fields, tags, rng)
    finally:
        docgen.make_schema_and_gt = orig


MON3 = [m[:3] for m in MONTHS]


def fmt_d(d, style):
    if style == "d_mon_y":
        return f"{d.day:02d} {MON3[d.month - 1]} {d.year}"
    if style == "d_month_y":
        return f"{d.day:02d} {MONTHS[d.month - 1]} {d.year}"
    if style == "dmy_slash":
        return f"{d.day:02d}/{d.month:02d}/{d.year}"
    if style == "dmy_dash":
        return f"{d.day:02d}-{d.month:02d}-{d.year}"
    if style == "dmy_dash_mon":
        return f"{d.day:02d}-{MON3[d.month - 1]}-{d.year}"
    if style == "dmy_dot":
        return f"{d.day:02d}.{d.month:02d}.{d.year}"
    if style == "iso":
        return d.isoformat()
    return f"{MON3[d.month - 1]} {d.day}, {d.year}"


DATE_STYLES = ["d_mon_y", "d_month_y", "dmy_slash", "dmy_dash", "dmy_dash_mon", "dmy_dot", "iso", "mon_d_y"]


def thr_txt(t):
    return f"{t:,}"


def wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return lines


def ocr_noise(text, rng, protect=()):
    """Mild scan/OCR artefacts that never alter protected substrings (GT facts)."""
    out = []
    for ln in text.split("\n"):
        if any(p and p in ln for p in protect):
            out.append(ln)
            continue
        r = rng.random()
        if r < 0.04 and len(ln) > 6 and ln[-1].isalpha():
            ln = ln[:-1]                                   # dropped last glyph ("Tota")
        elif r < 0.07:
            ln = ln.replace(" .", " .").replace(":", " :", 1)
        elif r < 0.09 and re.search(r"\d,\d{3}\.\d\d", ln):
            ln = re.sub(r"(\d,\d{2,3})\.(\d\d)\b", r"\1·\2", ln, count=1)   # middle dot instead of decimal point
        out.append(ln)
    return "\n".join(out)


def amount_to_words(n):
    ones = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
            "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
    tens = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]

    def two(x):
        return ones[x] if x < 20 else (tens[x // 10] + (" " + ones[x % 10] if x % 10 else ""))

    def three(x):
        h, rest = divmod(x, 100)
        s = (ones[h] + " Hundred") if h else ""
        return (s + (" " if s and rest else "") + (two(rest) if rest else "")).strip()
    rupees = int(n)
    paise = int(round((n - rupees) * 100))
    parts = []
    for div, name in [(10 ** 7, "Crore"), (10 ** 5, "Lakh"), (1000, "Thousand")]:
        q, rupees = divmod(rupees, div)
        if q:
            parts.append((three(q) if q < 1000 else str(q)) + " " + name)
    if rupees:
        parts.append(three(rupees))
    s = "Rupees " + " ".join(parts or ["Zero"])
    if paise:
        s += f" and {two(paise)} Paise"
    return s + " Only"


# ----------------------------------------------------------------- reference data
STATES = {  # code: (state, [cities])
    "01": ("Jammu and Kashmir", ["Srinagar", "Jammu"]), "02": ("Himachal Pradesh", ["Shimla", "Solan", "Baddi"]),
    "03": ("Punjab", ["Ludhiana", "Amritsar", "Jalandhar", "Mohali"]), "04": ("Chandigarh", ["Chandigarh"]),
    "05": ("Uttarakhand", ["Dehradun", "Haridwar", "Rudrapur"]), "06": ("Haryana", ["Gurugram", "Faridabad", "Panipat", "Karnal"]),
    "07": ("Delhi", ["New Delhi", "Delhi"]), "08": ("Rajasthan", ["Jaipur", "Udaipur", "Jodhpur", "Kota", "Bhilwara"]),
    "09": ("Uttar Pradesh", ["Lucknow", "Noida", "Kanpur", "Agra", "Varanasi", "Ghaziabad"]),
    "10": ("Bihar", ["Patna", "Gaya", "Muzaffarpur"]), "18": ("Assam", ["Guwahati", "Dibrugarh"]),
    "19": ("West Bengal", ["Kolkata", "Howrah", "Durgapur", "Siliguri"]), "20": ("Jharkhand", ["Ranchi", "Jamshedpur", "Dhanbad"]),
    "21": ("Odisha", ["Bhubaneswar", "Cuttack", "Rourkela"]), "22": ("Chhattisgarh", ["Raipur", "Bhilai", "Bilaspur"]),
    "23": ("Madhya Pradesh", ["Indore", "Bhopal", "Jabalpur", "Gwalior"]),
    "24": ("Gujarat", ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Morbi", "Vapi"]),
    "27": ("Maharashtra", ["Mumbai", "Pune", "Nagpur", "Nashik", "Aurangabad", "Thane"]), "30": ("Goa", ["Panaji", "Margao", "Vasco da Gama"]),
    "29": ("Karnataka", ["Bengaluru", "Mysuru", "Hubballi", "Mangaluru", "Belagavi"]),
    "32": ("Kerala", ["Kochi", "Thiruvananthapuram", "Kozhikode", "Thrissur"]),
    "33": ("Tamil Nadu", ["Chennai", "Coimbatore", "Madurai", "Tiruppur", "Salem", "Hosur"]),
    "36": ("Telangana", ["Hyderabad", "Warangal", "Secunderabad"]), "37": ("Andhra Pradesh", ["Visakhapatnam", "Vijayawada", "Guntur", "Nellore"]),
}
SURNAMES = ["Agarwal", "Bhatia", "Chopra", "Desai", "Goyal", "Iyengar", "Joshi", "Kapoor", "Lal", "Mehta", "Nair",
            "Oberoi", "Patel", "Qureshi", "Rao", "Sethi", "Thakkar", "Upadhyay", "Varma", "Wadhwa", "Yadav", "Zaveri",
            "Bhandari", "Chandra", "Dhillon", "Gupta", "Hegde", "Jain", "Khanna", "Malhotra", "Naidu", "Pillai",
            "Reddy", "Saxena", "Tiwari", "Vohra", "Banerjee", "Chatterjee", "Mukherjee", "Ghoshal", "Kulkarni",
            "Deshpande", "Shetty", "Menon", "Krishnan", "Arora", "Sinha", "Purohit", "Rathore", "Solanki", "Parikh"]
FIRSTS = ["Aarav", "Ishita", "Kabir", "Meera", "Rohan", "Sneha", "Vikram", "Ananya", "Arjun", "Divya", "Farhan",
          "Gauri", "Harsh", "Jaya", "Karan", "Lavanya", "Manish", "Neha", "Pranav", "Ritika", "Sahil", "Tanvi",
          "Uday", "Varsha", "Yash", "Zoya", "Aditi", "Bhavesh", "Chirag", "Deepika", "Eshan", "Hema", "Imran", "Kavya",
          "Nikhil", "Pooja", "Rahul", "Shreya", "Tarun", "Vidya", "Abhishek", "Mitali", "Naveen", "Shalini"]
BIZ_WORDS = ["Polymers", "Textiles", "Engineering", "Agro Foods", "Pharma", "Steel", "Electricals", "Packaging",
             "Chemicals", "Infratech", "Logistics", "Ceramics", "Healthcare", "Auto Components", "Paper Mills",
             "Garments", "Spices", "Hardware", "Fasteners", "Cables", "Solar Systems", "Organics", "Plastics",
             "Glassware", "Furnishings", "Instruments", "Tools", "IT Services", "Consultants", "Interiors"]
PREFIX = ["Shree", "Sri", "Om", "Ganesh", "Laxmi", "Sai", "Balaji", "Krishna", "Ambika", "Vardhman", "Mahavir",
          "Navkar", "Siddhi", "Surya", "Kaveri", "Narmada", "Ganga", "Himalaya", "Sahyadri", "Deccan", "Coromandel",
          "Malwa", "Konark", "Trident", "Pinnacle", "Apex", "Zenith", "Orbit", "Vertex", "Unity", "Pioneer", "Royal"]
SUFFIX = ["Pvt Ltd", "Private Limited", "Traders", "Enterprises", "Industries", "LLP", "& Co.", "Corporation",
          "Solutions Pvt Ltd", "Agencies", "Ltd", "Brothers", "Exports"]
STREETS = ["MG Road", "Station Road", "Ring Road", "Nehru Nagar", "Gandhi Chowk", "Industrial Estate", "GIDC Phase II",
           "MIDC Area", "Sector 18", "Civil Lines", "Park Street", "Anna Salai", "Residency Road", "Linking Road",
           "Bazaar Peth", "Sadar Bazar", "Jubilee Hills", "Rajaji Marg", "Patel Nagar", "Laxmi Road", "Mount Road",
           "Old Industrial Area", "Transport Nagar", "Okhla Phase III", "Bhosari MIDC", "Peenya 2nd Stage"]
DOMAINS = ["com", "in", "co.in", "net"]

ITEMS = [  # (description, hsn, uom, lo, hi, qty_kind)
    ("Galvanised Iron Wire 12 SWG", "7217", "Kg", 60, 110, "kg"), ("Mild Steel Angle 50x50x5 mm", "7216", "Kg", 55, 85, "kg"),
    ("Stainless Steel Sheet 304 2mm", "7219", "Kg", 180, 290, "kg"), ("Aluminium Extrusion Profile 6063", "7604", "Kg", 240, 380, "kg"),
    ("PP Woven Fabric Roll 90 GSM", "5407", "Mtr", 18, 45, "int"), ("Cotton Yarn 30s Combed", "5205", "Kg", 240, 380, "kg"),
    ("Basmati Rice 1121 Steam (25 kg bag)", "1006", "Bag", 1800, 2900, "int"), ("Turmeric Finger Salem", "0910", "Kg", 110, 220, "kg"),
    ("Cumin Seeds Machine Clean", "0909", "Kg", 280, 520, "kg"), ("Refined Sunflower Oil 15L Tin", "1512", "Tin", 1700, 2400, "int"),
    ("Ordinary Portland Cement 53 Grade", "2523", "Bag", 340, 430, "int"), ("TMT Rebar Fe 550D 12mm", "7214", "MT", 52000, 68000, "int"),
    ("Vitrified Floor Tile 600x600 mm", "6907", "Box", 520, 980, "int"), ("Wall Putty White 20kg", "3214", "Bag", 420, 760, "int"),
    ("Acrylic Emulsion Paint 20L", "3209", "Bucket", 3200, 6800, "int"), ("PVC Conduit Pipe 25mm 3m", "3917", "Nos", 48, 95, "int"),
    ("CPVC Pipe 1 inch SDR 11", "3917", "Mtr", 120, 210, "int"), ("Ball Valve Brass 1 inch", "8481", "Nos", 380, 760, "int"),
    ("Copper Flexible Cable 2.5 sqmm 90m", "8544", "Coil", 2600, 4200, "int"), ("MCB Double Pole 32A C-Curve", "8536", "Nos", 420, 980, "int"),
    ("LED Street Light 90W", "9405", "Nos", 2900, 5400, "int"), ("Ceiling Fan 1200mm BLDC", "8414", "Nos", 2600, 4300, "int"),
    ("Three Phase Induction Motor 7.5HP", "8501", "Nos", 24000, 41000, "int"), ("Centrifugal Monoblock Pump 2HP", "8413", "Nos", 9800, 17500, "int"),
    ("Servo Voltage Stabiliser 15kVA", "8504", "Nos", 38000, 72000, "int"), ("Online UPS 10kVA with Battery Bank", "8504", "Set", 145000, 260000, "int"),
    ("Laptop Core i5 16GB 512GB SSD", "8471", "Nos", 52000, 78000, "int"), ("27 inch IPS Monitor", "8528", "Nos", 11500, 19800, "int"),
    ("Network Switch 24 Port Managed", "8517", "Nos", 14500, 32000, "int"), ("Cat6 UTP Cable Box 305m", "8544", "Box", 6200, 9800, "int"),
    ("Thermal Receipt Paper Roll 79mm", "4811", "Roll", 28, 55, "int"), ("Corrugated Box 5 Ply 18x12x12", "4819", "Nos", 24, 62, "int"),
    ("Stretch Wrap Film 23 micron", "3920", "Roll", 340, 620, "int"), ("HDPE Granules Blow Grade", "3901", "Kg", 98, 135, "kg"),
    ("Caustic Soda Flakes 98%", "2815", "Kg", 42, 68, "kg"), ("Hydrogen Peroxide 50% w/w", "2847", "Kg", 38, 64, "kg"),
    ("Industrial Safety Helmet ISI", "6506", "Nos", 140, 290, "int"), ("Nitrile Disposable Gloves (Box of 100)", "4015", "Box", 380, 720, "int"),
    ("Surgical Face Mask 3 Ply (Box of 50)", "6307", "Box", 85, 210, "int"), ("Paracetamol Tablets 500mg (Strip of 10)", "3004", "Strip", 11, 24, "int"),
    ("Office Chair Mesh High Back", "9401", "Nos", 4200, 9800, "int"), ("Steel Almirah 4 Door", "9403", "Nos", 11800, 19500, "int"),
    ("Printed Cotton Bedsheet Double", "6302", "Nos", 420, 980, "int"), ("Men's Formal Shirt Cotton", "6205", "Nos", 480, 1150, "int"),
    ("Hand Sanitiser 5L Can", "3808", "Can", 620, 1250, "int"), ("Diesel Generator Annual Maintenance", "998717", "Job", 18000, 64000, "int"),
    ("Annual Maintenance Contract - CCTV System", "998713", "Job", 12000, 48000, "int"), ("Cloud Server Hosting (Monthly)", "998315", "Month", 6500, 42000, "int"),
    ("Software Development Services - Module Build", "998314", "Hrs", 900, 2600, "int"), ("Digital Marketing Retainer", "998361", "Month", 25000, 120000, "int"),
    ("Statutory Audit Fees", "998221", "Job", 45000, 240000, "int"), ("Goods Transport Agency Freight Charges", "996791", "Trip", 9000, 68000, "int"),
    ("Security Guard Services (12 hr shift)", "998525", "Month", 17000, 26000, "int"), ("Housekeeping Services", "998533", "Month", 14000, 52000, "int"),
    ("Civil Repair Work - Factory Shed", "995414", "Job", 60000, 480000, "int"), ("Machine Installation and Commissioning", "998732", "Job", 22000, 160000, "int"),
    ("Training Workshop on Lean Manufacturing", "999293", "Day", 18000, 55000, "int"), ("Equipment Rental - Forklift 3T", "997319", "Day", 3200, 7600, "int"),
    ("Courier Charges - Express Parcel", "996812", "Nos", 120, 680, "int"), ("Printing of Product Catalogue A4 32pp", "4911", "Nos", 38, 96, "int"),
    ("Sugar M-30 (50 kg bag)", "1701", "Bag", 1850, 2300, "int"), ("Toor Dal Premium", "0713", "Kg", 120, 175, "kg"),
    ("Polyester Thread Spool 5000m", "5401", "Nos", 65, 140, "int"), ("Hydraulic Hose Assembly 1/2 inch", "4009", "Nos", 780, 1900, "int"),
    ("Bearing 6205 ZZ", "8482", "Nos", 95, 260, "int"), ("V-Belt B-52", "4010", "Nos", 210, 460, "int"),
    ("Welding Electrode E6013 3.15mm", "8311", "Kg", 135, 210, "kg"), ("Solar PV Module 540Wp Mono PERC", "8541", "Nos", 11800, 15400, "int"),
    ("Lithium Battery Pack 48V 100Ah", "8507", "Nos", 62000, 98000, "int"), ("Water Purifier RO 25 LPH Commercial", "8421", "Nos", 21000, 46000, "int"),
]
RATE_FOR = {}  # deterministic-ish typical GST per HSN prefix; we still randomise
RATES = [0, 5, 12, 18, 28]
UNITS_QDEC = ["Kg"]

TERMS = [("Net {n}", True), ("{n} days credit", True), ("Payment within {n} days", True), ("Net {n} days", True),
         ("Immediate", False), ("Against delivery", False), ("50% advance, balance on delivery", False),
         ("100% advance", False), ("Due on receipt", False)]

INV_QUESTIONS = ["Read this GST invoice and fill in the requested fields.",
                 "Extract the invoice details according to the schema.",
                 "Capture the parties, amounts and line items from this invoice.",
                 "Pull the billing information from this tax invoice into the given JSON structure.",
                 "What are the key details of this invoice? Return them using the schema.",
                 "Fill in the schema from this tax invoice.",
                 "Extract the requested header facts and computed totals from this GST invoice.",
                 "Using the invoice below, populate the JSON fields."]

V1_LAYOUTS = ["classic_gst", "modern", "ledger_long", "kv_block", "ocr_flat"]
# v3 train layouts (new doc types/wording + extra computed fields; see "v3" section below)
NEW_LAYOUTS = ["einvoice_irn", "thermal_retail", "services_tds", "credit_note", "export_lut", "two_col_ocr"]
TRAIN_LAYOUTS = V1_LAYOUTS + NEW_LAYOUTS
DEV_LAYOUT = "itemized_blocks"


def gstin(code, rng):
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    pan = "".join(rng.choice(L) for _ in range(5)) + "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice(L)
    return f"{code}{pan}{rng.randint(1, 9)}Z{rng.choice(L + '0123456789')}"


def company(rng):
    a = rng.random()
    if a < 0.45:
        base = rng.choice(SURNAMES)
    elif a < 0.85:
        base = rng.choice(PREFIX)
    else:
        base = rng.choice(PREFIX) + " " + rng.choice(SURNAMES)
    return f"{base} {rng.choice(BIZ_WORDS)} {rng.choice(SUFFIX)}"


def party(rng, code=None):
    code = code or rng.choice(list(STATES))
    st, cities = STATES[code]
    name = company(rng)
    slug = re.sub(r"[^a-z]", "", name.split()[0].lower())
    return {"name": name, "code": code, "state": st, "city": rng.choice(cities),
            "addr": f"{rng.randint(1, 999)}, {rng.choice(STREETS)}", "pin": str(rng.randint(110001, 855999)),
            "gstin": gstin(code, rng), "email": f"{rng.choice(['accounts', 'billing', 'sales', 'finance', 'info'])}@{slug}.{rng.choice(DOMAINS)}",
            "phone": f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}"}


def make_doc(rng):
    seller = party(rng)
    inter = rng.random() < 0.55
    buyer = party(rng) if inter else party(rng, seller["code"])
    if inter and buyer["code"] == seller["code"]:
        buyer = party(rng, rng.choice([c for c in STATES if c != seller["code"]]))
    consignee = None
    if rng.random() < 0.3:
        consignee = party(rng, buyer["code"] if rng.random() < 0.7 else None)
        if rng.random() < 0.3:  # person consignee
            consignee["name"] = f"{rng.choice(FIRSTS)} {rng.choice(SURNAMES)}"
    pos = (consignee or buyer)["code"] if rng.random() < 0.85 else buyer["code"]
    igst = pos != seller["code"]
    year = rng.choice([2025, 2026, 2026])
    inv_date = dt.date(year, 1, 1) + dt.timedelta(days=rng.randint(0, 364))
    fy = f"{inv_date.year if inv_date.month >= 4 else inv_date.year - 1}"
    fy2 = f"{fy}-{(int(fy) + 1) % 100:02d}"
    num_style = rng.randrange(6)

    def num():
        n = rng.randint(1, 9999)
        return [f"INV/{fy2}/{n:04d}", f"SI-{fy[2:]}-{n:04d}", f"GST-{n}", f"{rng.choice(['TI', 'BL', 'KA', 'MH'])}/{n:05d}/{fy[2:]}",
                f"{fy2}/{n:04d}", f"B{rng.randint(10, 99)}-{n:05d}"][num_style]
    inv_no = num()
    revised = rng.random() < 0.18
    orig_no = num() if revised else None
    po = rng.choice([f"PO-{rng.randint(10000, 99999)}", f"PO/{fy2}/{rng.randint(100, 9999)}", f"{rng.randint(4500000000, 4599999999)}"]) if rng.random() < 0.5 else None
    so = f"SO/{rng.randint(1000, 9999)}" if rng.random() < 0.4 else None
    eway = str(rng.randint(10 ** 11, 10 ** 12 - 1)) if rng.random() < 0.3 else None
    vehicle = f"{rng.choice(['MH', 'GJ', 'KA', 'TN', 'DL', 'HR', 'UP', 'RJ'])}{rng.randint(1, 50):02d}{rng.choice(['AB', 'CK', 'GT', 'MX', 'PQ'])}{rng.randint(1000, 9999)}" if (eway or rng.random() < 0.2) else None
    t, has_days = rng.choice(TERMS)
    n_days = rng.choice([7, 10, 15, 21, 30, 45, 60, 90])
    terms = t.format(n=n_days) if rng.random() < 0.8 else None
    due = None
    if has_days and terms and rng.random() < 0.85:
        due = inv_date + dt.timedelta(days=n_days)
    elif rng.random() < 0.25:
        due = inv_date + dt.timedelta(days=rng.choice([10, 15, 30]))
    # lines
    n_lines = rng.choice([rng.randint(3, 8), rng.randint(3, 12), rng.randint(8, 25)])
    with_disc = rng.random() < 0.35
    items = rng.sample(ITEMS, min(n_lines, len(ITEMS)))
    lines = []
    for desc, hsn, uom, lo, hi, qk in items:
        if qk == "kg":
            qty = round(rng.uniform(1, 400 if hi < 300 else 120), rng.choice([0, 1, 2]))
        elif hi > 20000:
            qty = rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 6])
        elif hi > 2000:
            qty = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
        else:
            qty = rng.choice([1, 2, 3, 4, 5, 6, 10, 12, 20, 24, 25, 50, 100, rng.randint(1, 500)])
        if uom in ("MT",):
            qty = rng.choice([1, 2, 3, 5, 8, 10, 12.5, 15])
        if qty == int(qty):
            qty = int(qty)
        rate = r2(rng.uniform(lo, hi))
        rate_g = rng.choice([5, 12, 18, 18, 18, 28]) if not hsn.startswith("99") else rng.choice([5, 12, 18, 18, 18])
        if rng.random() < 0.04:
            rate_g = 0
        disc = rng.choice([0, 0, 2, 5, 7.5, 10, 12, 15]) if with_disc else 0
        gross = r2(qty * rate)
        taxable = r2(gross * (1 - disc / 100))
        if taxable <= 0:
            taxable = gross
        half = r2(taxable * rate_g / 200)
        tax = r2(half * 2) if not igst else r2(taxable * rate_g / 100)
        lines.append(dict(desc=desc, hsn=hsn, uom=uom, qty=qty, rate=rate, disc=disc, gross=gross, taxable=taxable,
                          gst=rate_g, tax=tax, half=half))
    taxable_total = r2(sum(l["taxable"] for l in lines))
    tax_total = r2(sum(l["tax"] for l in lines))
    cgst = r2(sum(l["half"] for l in lines)) if not igst else None
    exact = r2(taxable_total + tax_total)
    roundoff = r2(round(exact) - exact) if rng.random() < 0.75 else 0.0
    grand = r2(exact + roundoff)
    paid = r2(grand * rng.choice([0.25, 0.3, 0.5, 0.2])) if rng.random() < 0.2 else None
    bank = None
    if rng.random() < 0.4:
        bk = rng.choice([("State Bank of India", "SBIN"), ("HDFC Bank", "HDFC"), ("ICICI Bank", "ICIC"), ("Kotak Mahindra Bank", "KKBK"),
                         ("Axis Bank", "UTIB"), ("Bank of Baroda", "BARB"), ("Punjab National Bank", "PUNB"), ("Canara Bank", "CNRB")])
        bank = {"bank": bk[0], "acct": str(rng.randint(10 ** 11, 10 ** 14 - 1)), "ifsc": f"{bk[1]}0{rng.randint(0, 99999):05d}",
                "branch": seller["city"]}
    return dict(seller=seller, buyer=buyer, consignee=consignee, pos=pos, igst=igst, inv_date=inv_date, inv_no=inv_no,
                revised=revised, orig_no=orig_no, po=po, so=so, eway=eway, vehicle=vehicle, terms=terms, due=due,
                lines=lines, taxable_total=taxable_total, tax_total=tax_total, cgst=cgst, roundoff=roundoff,
                grand=grand, paid=paid, bank=bank, with_disc=with_disc)


# ----------------------------------------------------------------- rendering
def _labels(rng):
    return dict(
        inv=rng.choice(["Invoice No", "Invoice No.", "Bill No", "Inv #", "Invoice Number", "Tax Invoice No", "Inv. No."]),
        date=rng.choice(["Invoice Date", "Dated", "Date", "Bill Date", "Inv. Date", "Date of Issue"]),
        due=rng.choice(["Due Date", "Payment Due", "Due On", "Pay By", "Payment Due Date"]),
        po=rng.choice(["PO No", "Buyer's Order No.", "Your PO", "P.O. Number", "Purchase Order No", "Customer PO"]),
        so=rng.choice(["Sales Order Ref.", "Our Order Ref", "SO No", "Order Ref"]),
        eway=rng.choice(["E-Way Bill No", "e-Way Bill No.", "EWB No", "E-way Bill Number"]),
        orig=rng.choice(["Supersedes Invoice", "Revised against Invoice No", "Original Invoice No", "Replaces Invoice", "Ref. Original Invoice"]),
        terms=rng.choice(["Payment Terms", "Terms of Payment", "Mode/Terms of Payment", "Terms"]),
        pos=rng.choice(["Place of Supply", "Place Of Supply", "POS"]),
        vehicle=rng.choice(["Vehicle No", "Vehicle", "Motor Vehicle No."]),
    )


def _pos_txt(doc, rng, style):
    st = STATES[doc["pos"]][0]
    return [f"{st} ({doc['pos']})", f"{doc['pos']}-{st}", f"{st}, Code: {doc['pos']}", f"{st} - {doc['pos']}"][style]


class R:
    """Per-document rendering choices."""

    def __init__(self, doc, rng):
        self.rng = rng
        self.ds = rng.choice(DATE_STYLES)
        self.ns = rng.choice(["indian", "indian", "western", "plain"])
        self.lb = _labels(rng)
        self.pos_style = rng.randrange(4)
        self.cur = rng.choice(["₹ ", "Rs. ", "INR ", ""])

    def d(self, x):
        return fmt_d(x, self.ds)

    def n(self, x):
        return inr(x, self.rng, self.ns)

    def q(self, x):
        return str(x)


def _tax_summary(doc, rr, lines_out):
    if doc["igst"]:
        lines_out.append(rr.rng.choice(["IGST", "Add: IGST", "Integrated GST", "IGST Output"]))
        lines_out.append(rr.n(doc["tax_total"]))
    else:
        lines_out += [rr.rng.choice(["CGST", "Add: CGST", "Central Tax"]), rr.n(doc["cgst"]),
                      rr.rng.choice(["SGST", "Add: SGST", "State Tax"]), rr.n(doc["cgst"])]
    if doc["roundoff"]:
        lines_out += [rr.rng.choice(["Round Off", "Rounding", "Less/Add: Round off"]), f"{doc['roundoff']:.2f}"]
    lines_out += [rr.rng.choice(["Total", "Invoice Total", "Grand Total", "Total Amount"]), rr.cur + rr.n(doc["grand"])]
    if doc["paid"]:
        lines_out += [rr.rng.choice(["Less: Advance Received", "Paid", "Amount Received"]), rr.n(doc["paid"]),
                      rr.rng.choice(["Balance Payable", "Amount due", "Balance Due"]), rr.n(r2(doc["grand"] - doc["paid"]))]
    if rr.rng.random() < 0.6:
        lines_out.append(rr.rng.choice(["Amount Chargeable (in words): ", "Total Invoice Value (in words): ", ""]) + amount_to_words(doc["grand"]))


def _party_block(p, rr, gst_label="GSTIN/UIN", show_state=True):
    out = [p["name"], f"{p['addr']}, {p['city']}", f"{p['state']} - {p['pin']}", f"{gst_label}: {p['gstin']}"]
    if show_state:
        out.append(f"State Name: {p['state']}, Code: {p['code']}")
    if rr.rng.random() < 0.6:
        out.append(f"Contact: {p['phone']}")
    if rr.rng.random() < 0.6:
        out.append(f"E-Mail: {p['email']}")
    return out


def _bank_lines(doc, rr):
    b = doc["bank"]
    if not b:
        return []
    return rr.rng.choice([
        ["Company's Bank Details", f"Bank Name: {b['bank']}", f"A/c No.: {b['acct']}", f"Branch & IFS Code: {b['branch']} & {b['ifsc']}"],
        ["PAY BY BANK TRANSFER", b["bank"], f"Account {b['acct']}", f"IFSC {b['ifsc']}"],
        [f"Bank: {b['bank']}, A/c {b['acct']}, IFSC {b['ifsc']}"]])


def _hdr_meta(doc, rr):
    lb = rr.lb
    meta = [(lb["inv"], doc["inv_no"]), (lb["date"], rr.d(doc["inv_date"]))]
    if doc["revised"]:
        meta.append((lb["orig"], doc["orig_no"]))
    if doc["po"]:
        meta.append((lb["po"], doc["po"]))
    if doc["so"]:
        meta.append((lb["so"], doc["so"]))
    if doc["due"]:
        meta.append((lb["due"], rr.d(doc["due"])))
    if doc["eway"]:
        meta.append((lb["eway"], doc["eway"]))
    if doc["vehicle"]:
        meta.append((lb["vehicle"], doc["vehicle"]))
    if doc["terms"] and rr.rng.random() < 0.5:
        meta.append((lb["terms"], doc["terms"]))
        rr.terms_done = True
    return meta


def render_classic(doc, rr):
    rng = rr.rng
    s, b = doc["seller"], doc["buyer"]
    o = ["REVISED TAX INVOICE" if doc["revised"] else "TAX INVOICE", s["name"]]
    meta = _hdr_meta(doc, rr)
    left = [f"{s['addr']}, {s['city']}", f"{s['state']} - {s['pin']}", f"GSTIN/UIN: {s['gstin']}",
            f"State Name: {s['state']}, Code: {s['code']}"]
    if rng.random() < 0.5:
        left.append(f"Ph: {s['phone']}")
    if rng.random() < 0.5:
        left.append(f"E-Mail: {s['email']}")
    # OCR two-column interleave
    right = []
    for k, v in meta:
        right += [k, v]
    i = j = 0
    while i < len(left) or j < len(right):
        if j < len(right):
            o.append(right[j]); j += 1
        if i < len(left) and rng.random() < 0.6:
            o.append(left[i]); i += 1
        elif j >= len(right) and i < len(left):
            o.append(left[i]); i += 1
    if doc["consignee"]:
        bb, cc = _party_block(b, rr), _party_block(doc["consignee"], rr)
        o += ["Buyer (Bill to)", "Consignee (Ship to)"]
        for x, y in zip(bb + [""] * 9, cc + [""] * 9):
            if x: o.append(x)
            if y: o.append(y)
    else:
        o.append("Buyer (Bill to)")
        o += _party_block(b, rr)
    o.append(f"{rr.lb['pos']}: {_pos_txt(doc, rng, rr.pos_style)}")
    hdr = "HSN/SAC Qty Unit Rate " + ("Disc % " if doc["with_disc"] else "") + "Taxable Value GST % Tax Amt"
    o += ["SI", "Description of Goods/Services", hdr] if rng.random() < 0.5 else ["SI Description of Goods/Services " + hdr]
    for i, l in enumerate(doc["lines"], 1):
        parts = [l["hsn"], rr.q(l["qty"]), l["uom"], rr.n(l["rate"])] + ([f"{l['disc']:g}"] if doc["with_disc"] else []) + \
                [rr.n(l["taxable"]), f"{l['gst']}%", rr.n(l["tax"])]
        if len(l["desc"]) > 34 and rng.random() < 0.3:
            w = wrap(l["desc"], 30)
            o.append(f"{i} {w[0]}"); o += w[1:]
        else:
            o.append(f"{i} {l['desc']}")
        cut = rng.choice([len(parts), len(parts), 4, 5])
        o.append(" ".join(parts[:cut]))
        if cut < len(parts):
            o.append(" ".join(parts[cut:]))
    o += [rng.choice(["Taxable Value", "Total Taxable Value", "Sub Total"]), rr.n(doc["taxable_total"])]
    _tax_summary(doc, rr, o)
    if rng.random() < 0.6:
        o += ["HSN/SAC", "Taxable Value", "Rate", "Tax Amount"]
        for l in doc["lines"]:
            o += [l["hsn"], f"{rr.n(l['taxable'])} {l['gst']}%", rr.n(l["tax"])]
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"{rr.lb['terms']}: {doc['terms']}")
    o += _bank_lines(doc, rr)
    o += [f"for {s['name']}", "Authorised Signatory", "This is a Computer Generated Invoice"]
    return "\n".join(o)


def render_modern(doc, rr):
    rng = rr.rng
    s, b, c = doc["seller"], doc["buyer"], doc["consignee"]
    o = [s["name"], "Revised Invoice" if doc["revised"] else rng.choice(["Invoice", "Tax Invoice"]), s["addr"],
         f"{s['city']}, {s['state']} {s['pin']}", f"GSTIN {s['gstin']}", f"# {doc['inv_no']}", f"{s['email']} | {s['phone']}"]
    o += ["BILLED TO"] + (["DELIVER TO"] if c else []) + ["ISSUE DATE"]
    o.append(b["name"])
    if c: o.append(c["name"])
    o.append(rr.d(doc["inv_date"]))
    o.append(b["addr"])
    if c: o.append(c["addr"])
    o.append(f"{b['city']}, {b['state']} {b['pin']}")
    if c: o.append(f"{c['city']}, {c['state']} {c['pin']}")
    if doc["due"]:
        o += ["DUE DATE"]
    o.append(f"GSTIN {b['gstin']}")
    if c: o.append(f"GSTIN {c['gstin']}")
    if doc["due"]:
        o.append(rr.d(doc["due"]))
    o += ["PLACE OF SUPPLY", _pos_txt(doc, rng, rr.pos_style)]
    for k, v in [("YOUR PO", doc["po"]), ("OUR ORDER REF", doc["so"]), ("E-WAY BILL", doc["eway"]),
                 ("REPLACES INVOICE", doc["orig_no"]), ("VEHICLE NO", doc["vehicle"])]:
        if v: o += [k, v]
    o += ["Item", "HSN/SAC Qty Unit price " + ("Disc " if doc["with_disc"] else "") + "GST Amount"]
    for l in doc["lines"]:
        o.append(l["desc"])
        tail = f"{rr.q(l['qty'])} {l['uom']} {rr.n(l['rate'])} " + (f"{l['disc']:g}% " if doc["with_disc"] else "") + f"{l['gst']}% {rr.n(l['taxable'])}"
        o += [l["hsn"], tail] if rng.random() < 0.5 else [f"{l['hsn']} {tail}"]
    o += ["Subtotal (taxable)", rr.cur + rr.n(doc["taxable_total"])]
    if doc["igst"]:
        o += ["Integrated GST", rr.cur + rr.n(doc["tax_total"])]
    else:
        o += ["CGST", rr.cur + rr.n(doc["cgst"]), "SGST", rr.cur + rr.n(doc["cgst"])]
    if doc["roundoff"]:
        o += ["Rounding", f"{doc['roundoff']:.2f}"]
    o += ["Total", rr.cur + rr.n(doc["grand"])]
    if doc["paid"]:
        o += ["Paid", rr.cur + rr.n(doc["paid"]), "Amount due", rr.cur + rr.n(r2(doc["grand"] - doc["paid"]))]
    o.append(amount_to_words(doc["grand"]))
    if doc["terms"]:
        o += ["PAYMENT TERMS", doc["terms"]]
    o += _bank_lines(doc, rr)
    o.append(f"Thank you for your business. Subject to {s['city']} jurisdiction.")
    return "\n".join(o)


def render_ledger(doc, rr):
    rng = rr.rng
    s, b, c = doc["seller"], doc["buyer"], doc["consignee"]
    per = rng.randint(7, 12)
    chunks = [doc["lines"][i:i + per] for i in range(0, len(doc["lines"]), per)]
    if len(chunks) == 1 and len(doc["lines"]) > 5:
        h = len(doc["lines"]) // 2
        chunks = [doc["lines"][:h], doc["lines"][h:]]
    npg = len(chunks)
    head = [s["name"], "REVISED TAX INVOICE" if doc["revised"] else "TAX INVOICE",
            f"{s['addr']}, {s['city']}, {s['state']} - {s['pin']}", f"{rr.lb['inv']}: {doc['inv_no']}",
            f"GSTIN: {s['gstin']} {s['email']}", f"{rr.lb['date']}: {rr.d(doc['inv_date'])}"]
    thead = ["S.No", "Description", "HSN/SAC Qty UOM Rate (INR)" + (" Disc%" if doc["with_disc"] else ""), "Taxable GST", "Value Rate", "GST Amt"]
    o, run = [], 0.0
    for pi, ch in enumerate(chunks):
        o += head + [f"Page {pi + 1} of {npg}"]
        if pi == 0:
            o += ["Details of Receiver (Billed to)", f"Name: {b['name']}", f"Address: {b['addr']}, {b['city']} - {b['pin']}",
                  f"State: {b['state']} State Code: {b['code']}", f"{rr.lb['pos']}: {_pos_txt(doc, rng, rr.pos_style)}",
                  f"GSTIN: {b['gstin']}"]
            if c:
                o += ["Details of Consignee (Shipped to)", f"Name: {c['name']}", f"Address: {c['addr']}, {c['city']} - {c['pin']}",
                      f"GSTIN: {c['gstin']}"]
            for k, v in _hdr_meta(doc, rr)[2:]:
                o.append(f"{k}: {v}")
            if rng.random() < 0.5: o.append(f"Phone: {b['phone']}")
            if rng.random() < 0.5: o.append(f"Email: {b['email']}")
        o += thead
        if pi > 0:
            o += ["Brought forward from previous page", rr.n(run)]
        start = sum(len(x) for x in chunks[:pi])
        for k, l in enumerate(ch, start + 1):
            nums = f"{l['hsn']} {rr.q(l['qty'])} {l['uom']} {rr.n(l['rate'])}" + (f" {l['disc']:g}" if doc["with_disc"] else "") + \
                   f" {rr.n(l['taxable'])} {l['gst']}% {rr.n(l['tax'])}"
            if rng.random() < 0.55:
                o.append(f"{k} {l['desc']} {nums}")
            else:
                o += [f"{k} {l['desc']}", nums]
            run = r2(run + l["taxable"])
        if pi < npg - 1:
            o += ["Carried forward to next page", rr.n(run), ""]
    o += ["Total Taxable Value", rr.n(doc["taxable_total"])]
    _tax_summary(doc, rr, o)
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"Terms of payment: {doc['terms']}")
    o += _bank_lines(doc, rr) + [f"For {s['name']}", "Authorised Signatory"]
    return "\n".join(o)


def render_kv(doc, rr):
    rng = rr.rng
    s, b, c = doc["seller"], doc["buyer"], doc["consignee"]
    sep = rng.choice([" : ", ": ", " - ", "\t"])
    o = [("REVISED " if doc["revised"] else "") + rng.choice(["TAX INVOICE", "GST INVOICE", "INVOICE"]), "", "Invoice Details"]
    for k, v in _hdr_meta(doc, rr):
        o.append(f"{k}{sep}{v}")
    o.append(f"{rr.lb['pos']}{sep}{_pos_txt(doc, rng, rr.pos_style)}")
    o.append(f"Reverse Charge{sep}No")
    for title, p in [(rng.choice(["Supplier Details", "Seller", "From"]), s), (rng.choice(["Recipient Details", "Bill To", "Buyer"]), b)] + \
            ([(rng.choice(["Ship To", "Consignee"]), c)] if c else []):
        o += ["", title, f"Name{sep}{p['name']}", f"Address{sep}{p['addr']}, {p['city']}, {p['state']} - {p['pin']}",
              f"GSTIN{sep}{p['gstin']}", f"State{sep}{p['state']} ({p['code']})"]
        if rng.random() < 0.5: o.append(f"Phone{sep}{p['phone']}")
        if rng.random() < 0.5: o.append(f"Email{sep}{p['email']}")
    o += ["", "Sr Item HSN Qty Unit Rate " + ("Disc% " if doc["with_disc"] else "") + "Taxable GST% " + ("IGST" if doc["igst"] else "CGST SGST")]
    for i, l in enumerate(doc["lines"], 1):
        taxcols = rr.n(l["tax"]) if doc["igst"] else f"{rr.n(l['half'])} {rr.n(l['half'])}"
        o.append(f"{i} {l['desc']} {l['hsn']} {rr.q(l['qty'])} {l['uom']} {rr.n(l['rate'])} " +
                 (f"{l['disc']:g} " if doc["with_disc"] else "") + f"{rr.n(l['taxable'])} {l['gst']} {taxcols}")
    o += ["", f"Total Taxable Value{sep}{rr.n(doc['taxable_total'])}"]
    if doc["igst"]:
        o.append(f"IGST{sep}{rr.n(doc['tax_total'])}")
    else:
        o += [f"CGST{sep}{rr.n(doc['cgst'])}", f"SGST/UTGST{sep}{rr.n(doc['cgst'])}"]
    if doc["roundoff"]:
        o.append(f"Round Off{sep}{doc['roundoff']:.2f}")
    o.append(f"Invoice Value{sep}{rr.cur}{rr.n(doc['grand'])}")
    if doc["paid"]:
        o += [f"Advance Paid{sep}{rr.n(doc['paid'])}", f"Net Payable{sep}{rr.n(r2(doc['grand'] - doc['paid']))}"]
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"{rr.lb['terms']}{sep}{doc['terms']}")
    if doc["bank"]:
        bk = doc["bank"]
        o += ["", "Bank Details", f"Bank{sep}{bk['bank']}", f"Account No{sep}{bk['acct']}", f"IFSC{sep}{bk['ifsc']}"]
    o += ["", "Declaration: We declare that this invoice shows the actual price of the goods described.", f"For {s['name']}"]
    return "\n".join(o)


def render_ocr_flat(doc, rr):
    rng = rr.rng
    s, b, c = doc["seller"], doc["buyer"], doc["consignee"]
    j = lambda *xs: rng.choice(["", " "]).join(xs)  # noqa: E731
    o = [j(s["name"], ("REVISED " if doc["revised"] else "") + "TAX INVOICE"),
         j(f"{s['addr']}, {s['city']}", f"{s['state']}-{s['pin']}"), f"GSTIN:{s['gstin']} {j('Ph:', s['phone'])}"]
    meta = _hdr_meta(doc, rr)
    for a in range(0, len(meta), 2):
        o.append(" ".join(f"{k}:{v}" if rng.random() < 0.5 else f"{k} {v}" for k, v in meta[a:a + 2]))
    o.append(j("Bill To", b["name"]) + f" {b['addr']}, {b['city']}, {b['state']} {b['pin']} GSTIN:{b['gstin']}")
    if c:
        o.append(j("Ship To", c["name"]) + f" {c['addr']}, {c['city']} {c['pin']} GSTIN:{c['gstin']}")
    o.append(f"{rr.lb['pos']}:{_pos_txt(doc, rng, rr.pos_style)}")
    o.append("SrDescriptionHSN/SACQtyUnitRate" + ("Disc" if doc["with_disc"] else "") + "TaxableGST%Tax")
    for i, l in enumerate(doc["lines"], 1):
        o.append(f"{i}{l['desc']}{rng.choice(['', ' '])}{l['hsn']} {rr.q(l['qty'])}{l['uom']} {rr.n(l['rate'])} " +
                 (f"{l['disc']:g}% " if doc["with_disc"] else "") + f"{rr.n(l['taxable'])} {l['gst']}%{rng.choice(['', ' '])}{rr.n(l['tax'])}")
    tl = [f"TaxableValue {rr.n(doc['taxable_total'])}"]
    if doc["igst"]:
        tl.append(f"IGST {rr.n(doc['tax_total'])}")
    else:
        tl += [f"CGST {rr.n(doc['cgst'])}", f"SGST {rr.n(doc['cgst'])}"]
    if doc["roundoff"]:
        tl.append(f"RoundOff {doc['roundoff']:.2f}")
    tl.append(f"Total {rr.cur}{rr.n(doc['grand'])}")
    if doc["paid"]:
        tl += [f"Advance {rr.n(doc['paid'])}", f"BalanceDue {rr.n(r2(doc['grand'] - doc['paid']))}"]
    o.append(" ".join(tl))
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"{rr.lb['terms']}:{doc['terms']}")
    if doc["bank"]:
        bk = doc["bank"]
        o.append(f"Bank:{bk['bank']} A/c:{bk['acct']} IFSC:{bk['ifsc']}")
    o.append(f"for{s['name']} AuthorisedSignatory")
    return "\n".join(o)


def render_itemized(doc, rr):  # held-out dev layout
    rng = rr.rng
    s, b, c = doc["seller"], doc["buyer"], doc["consignee"]
    o = [f"{s['name']} | GSTIN {s['gstin']} | {s['addr']}, {s['city']}, {s['state']} {s['pin']}",
         ("Revised " if doc["revised"] else "") + "Tax Invoice",
         f"{rr.lb['inv']} {doc['inv_no']} issued on {rr.d(doc['inv_date'])}"]
    for k, v in _hdr_meta(doc, rr)[2:]:
        o.append(f"  {k} -> {v}")
    o += [f"Customer: {b['name']}, {b['addr']}, {b['city']}, {b['state']} {b['pin']} (GSTIN {b['gstin']})"]
    if c:
        o.append(f"Deliver at: {c['name']}, {c['addr']}, {c['city']} {c['pin']} (GSTIN {c['gstin']})")
    o.append(f"Supply state: {_pos_txt(doc, rng, rr.pos_style)}")
    for i, l in enumerate(doc["lines"], 1):
        o += [f"Item {i}: {l['desc']}", f"  HSN/SAC: {l['hsn']}   Quantity: {rr.q(l['qty'])} {l['uom']}   Unit Rate: {rr.n(l['rate'])}" +
              (f"   Discount: {l['disc']:g}%" if doc["with_disc"] else ""),
              f"  Taxable Amount: {rr.n(l['taxable'])}   GST @ {l['gst']}%: {rr.n(l['tax'])}"]
    o.append(f"Taxable total {rr.n(doc['taxable_total'])}; " + (f"IGST {rr.n(doc['tax_total'])}" if doc["igst"] else
             f"CGST {rr.n(doc['cgst'])}; SGST {rr.n(doc['cgst'])}") + (f"; round off {doc['roundoff']:.2f}" if doc["roundoff"] else "") +
             f"; amount payable {rr.cur}{rr.n(doc['grand'])}")
    if doc["paid"]:
        o.append(f"Received in advance {rr.n(doc['paid'])}, balance {rr.n(r2(doc['grand'] - doc['paid']))}")
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"Terms: {doc['terms']}")
    if doc["bank"]:
        bk = doc["bank"]
        o.append(f"Remit to {bk['bank']} a/c {bk['acct']} (IFSC {bk['ifsc']})")
    return "\n".join(o)


RENDER = {"classic_gst": render_classic, "modern": render_modern, "ledger_long": render_ledger, "kv_block": render_kv,
          "ocr_flat": render_ocr_flat, "itemized_blocks": render_itemized}

# ----------------------------------------------------------------- fields
OBJ_DESC = {"seller": "The business issuing the invoice.", "supplier": "The business issuing the invoice.",
            "vendor": "The business issuing the invoice.", "buyer": "The party being billed (Bill To).",
            "customer": "The party being billed (Bill To).", "bill_to": "The party being billed (Bill To).",
            "amount_summary": "Invoice-level amounts.", "totals": "Invoice-level amounts.",
            "analysis": "Figures worked out from the line items.", "computed_figures": "Figures worked out from the line items."}
NULLABLE = {k: "The separate shipping/consignee party, only if the document shows one. Use null if the document has no separate ship-to/consignee block."
            for k in ["consignee", "ship_to", "delivery_address"]}
NULLABLE.update({k: "Seller bank account for payment. Use null if no bank details are printed."
                 for k in ["bank_details", "remittance_account", "seller_bank"]})
ENUMS = {k: ["IGST", "CGST_SGST"] for k in ["tax_type", "gst_type", "tax_regime"]}


EXTRA_COMP = {"service_line_count", "highest_gst_rate", "largest_line_tax", "discounted_line_count", "distinct_gst_rates",
              "smallest_line_description"}


def computed_fields(doc, rng):
    L = doc["lines"]
    tx = [l["taxable"] for l in L]
    out = []
    a = out.append
    a(Field(("computed", rng.choice(["number_of_lines", "line_count", "item_count"])), "integer", "Number of billed line items." + INT, len(L)))
    a(Field(("computed", rng.choice(["total_discount_given", "discount_total"])), "number",
            "Total discount given across all lines (quantity x rate minus taxable value); 0 if none." + NUM,
            r2(sum(l["gross"] for l in L) - sum(tx))))
    a(Field(("computed", rng.choice(["lines_taxed_5_or_less", "low_rate_line_count"])), "integer",
            "Number of lines with a GST rate of 5% or less." + INT, sum(1 for l in L if l["gst"] <= 5)))
    days = (doc["due"] - doc["inv_date"]).days if doc["due"] else None
    a(Field(("computed", rng.choice(["credit_days", "days_until_due"])), "integer", "Days from the invoice date to the due date." + INT, days))
    a(Field(("computed", rng.choice(["total_tax", "gst_total"])), "number",
            "Total GST across all lines (CGST + SGST, or IGST), before any round-off." + NUM, doc["tax_total"]))
    a(Field(("computed", rng.choice(["smallest_line_taxable_value", "lowest_line_value"])), "number",
            "Taxable value of the smallest line." + NUM, min(tx)))
    a(Field(("computed", rng.choice(["low_rate_taxable_total", "taxable_at_5_or_less"])), "number",
            "Sum of the taxable values of lines with a GST rate of 5% or less; 0 if none." + NUM, r2(sum(l["taxable"] for l in L if l["gst"] <= 5))))
    thr = rng.choice([5000, 10000, 10000, 25000, 50000, 100000])
    a(Field(("computed", rng.choice(["count_large_lines", f"lines_{thr // 1000}k_or_more"])), "integer",
            f"Number of lines with a taxable value of {thr_txt(thr)} or more." + INT, sum(1 for v in tx if v >= thr)))
    top = max(l["gst"] for l in L)
    a(Field(("computed", rng.choice(["taxable_at_top_rate", "highest_rate_taxable_value"])), "number",
            "Sum of the taxable values of the lines with the highest GST rate on the invoice." + NUM, r2(sum(l["taxable"] for l in L if l["gst"] == top))))
    rt = rng.choice([18, 18, 12, 28, 5])
    a(Field(("computed", rng.choice([f"tax_on_{rt}_percent_lines", f"gst_{rt}_total"])), "number",
            f"Total GST on lines taxed at {rt}%; 0 if none." + NUM, r2(sum(l["tax"] for l in L if l["gst"] == rt))))
    big = max(L, key=lambda l: l["taxable"])
    a(Field(("computed", rng.choice(["largest_line_description", "biggest_item"])), "string",
            "Description, exactly as printed, of the line with the largest taxable value.", big["desc"]))
    # extra (non-practice but same style)
    a(Field(("computed", "service_line_count"), "integer", "Number of lines whose HSN/SAC code starts with 99 (services)." + INT,
            sum(1 for l in L if l["hsn"].startswith("99"))))
    a(Field(("computed", "highest_gst_rate"), "integer", "Highest GST rate on the invoice, as a whole-number percentage (e.g. 18)." + INT, top))
    a(Field(("computed", "largest_line_tax"), "number", "GST amount of the line with the largest taxable value." + NUM, big["tax"]))
    a(Field(("computed", "discounted_line_count"), "integer", "Number of lines that carry a discount; 0 if none." + INT,
            sum(1 for l in L if l["gross"] - l["taxable"] > 0.004)))
    a(Field(("computed", "distinct_gst_rates"), "integer", "Number of different GST rates used on the invoice." + INT, len({l["gst"] for l in L})))
    a(Field(("computed", "smallest_line_description"), "string", "Description, exactly as printed, of the line with the smallest taxable value.",
            min(L, key=lambda l: l["taxable"])["desc"]))
    if len({l["taxable"] for l in L}) < len(L):  # ties make extremes ambiguous: drop those
        out = [f for f in out if not any(t in f.path[-1] for t in ("largest", "smallest", "lowest", "biggest"))]
    return out


def fact_fields(doc, rng):
    s, b, c = doc["seller"], doc["buyer"], doc["consignee"]
    F = []
    a = F.append
    a(Field((rng.choice(["invoice_number", "invoice_no", "bill_number"]),), "string",
            "The number of this invoice exactly as printed (not a PO, order or earlier invoice number).", doc["inv_no"]))
    a(Field((rng.choice(["invoice_date", "date_of_issue", "bill_date"]),), "string", "Invoice date in ISO 8601 format (YYYY-MM-DD).", doc["inv_date"].isoformat()))
    a(Field((rng.choice(["due_date", "payment_due_date"]),), "string", "Payment due date in ISO 8601 format (YYYY-MM-DD).",
            doc["due"].isoformat() if doc["due"] else None))
    a(Field((rng.choice(["place_of_supply", "supply_state"]),), "string", "Place of supply as a state name only, without the state code.", STATES[doc["pos"]][0]))
    a(Field((rng.choice(["tax_type", "gst_type"]),), "string", "Which GST applies: IGST for inter-state supply, CGST_SGST for intra-state supply.",
            "IGST" if doc["igst"] else "CGST_SGST"))
    a(Field((rng.choice(["e_way_bill_number", "eway_bill_no"]),), "string", "E-way bill number.", doc["eway"]))
    a(Field((rng.choice(["original_invoice_number", "replaces_invoice"]),), "string",
            "If this is a revised invoice, the number of the earlier invoice it replaces.", doc["orig_no"]))
    a(Field((rng.choice(["payment_terms", "terms_of_payment"]),), "string", "Payment terms exactly as printed.", doc["terms"]))
    a(Field((rng.choice(["po_number", "purchase_order_number"]),), "string", "Buyer's purchase order number exactly as printed.", doc["po"]))
    a(Field(("vehicle_number",), "string", "Vehicle registration number exactly as printed.", doc["vehicle"]))
    # party groups (nested or flat)
    sg = rng.choice(["seller", "supplier", "vendor"])
    bg = rng.choice(["buyer", "customer", "bill_to"])
    nested = rng.random() < 0.6

    def pf(group, leaf, typ, desc, val):
        return Field((group, leaf) if nested else (f"{group}_{leaf}",), typ, desc, val)
    seller_opts = [pf(sg, rng.choice(["gstin", "gstin_uin"]), "string", "Seller's 15-character GSTIN.", s["gstin"]),
                   pf(sg, rng.choice(["pin_code", "pincode"]), "string", "Six-digit PIN code as a string.", s["pin"]),
                   pf(sg, "state", "string", "State name only, without any state code.", s["state"]),
                   pf(sg, "name", "string", "Name exactly as printed.", s["name"]),
                   pf(sg, "city", "string", "City name only.", s["city"])]
    buyer_opts = [pf(bg, rng.choice(["gstin", "gstin_uin"]), "string", "Buyer's 15-character GSTIN.", b["gstin"]),
                  pf(bg, rng.choice(["pin_code", "pincode"]), "string", "Six-digit PIN code as a string.", b["pin"]),
                  pf(bg, "state", "string", "State name only, without any state code.", b["state"]),
                  pf(bg, rng.choice(["name", "company_name"]), "string", "Name exactly as printed.", b["name"]),
                  pf(bg, "city", "string", "City name only.", b["city"])]
    groups = [rng.sample(seller_opts, rng.randint(1, 2)), rng.sample(buyer_opts, rng.randint(1, 2))]
    # consignee (nullable object) and bank (nullable object)
    cg = rng.choice(["consignee", "ship_to", "delivery_address"])
    cons = [Field((cg, "name"), "string", "Name exactly as printed.", c["name"] if c else None),
            Field((cg, "gstin"), "string", "GSTIN of the consignee.", c["gstin"] if c else None),
            Field((cg, "city"), "string", "City name only.", c["city"] if c else None)]
    groups.append(rng.sample(cons, 2))
    bkg = rng.choice(["bank_details", "remittance_account"])
    bk = doc["bank"]
    groups.append([Field((bkg, "account_number"), "string", "Account number as a string of digits.", bk["acct"] if bk else None),
                   Field((bkg, "ifsc"), "string", "11-character IFSC code.", bk["ifsc"] if bk else None)])
    ag = rng.choice(["amount_summary", "totals"])
    amts = [Field((ag, "grand_total"), "number", "Final invoice total including tax." + NUM, doc["grand"]),
            Field((ag, "taxable_value"), "number", "Total taxable value before GST." + NUM, doc["taxable_total"]),
            Field((ag, "igst"), "number", "Total IGST amount." + NUM, doc["tax_total"] if doc["igst"] else None),
            Field((ag, "cgst"), "number", "Total CGST amount." + NUM, None if doc["igst"] else doc["cgst"]),
            Field((ag, "sgst"), "number", "Total SGST amount." + NUM, None if doc["igst"] else doc["cgst"])]
    if doc["paid"]:
        amts.append(Field((ag, "amount_due"), "number", "Balance still payable." + NUM, r2(doc["grand"] - doc["paid"])))
    groups.append(rng.sample(amts, rng.randint(1, 3)))
    return F, groups


def select_fields(doc, rng):
    singles, groups = fact_fields(doc, rng)
    comp = computed_fields(doc, rng)
    n_comp = rng.randint(4, 8)
    total = rng.randint(max(8, n_comp + 3), 16)
    n_fact = total - n_comp
    # candidate fact units: singles + groups (a group counts as len(group))
    units = [[f] for f in singles] + groups
    null_units = [u for u in units if all(f.value is None for f in u)]
    full_units = [u for u in units if not all(f.value is None for f in u)]
    rng.shuffle(null_units); rng.shuffle(full_units)
    want_null = rng.choice([1, 1, 2, 2, 3])
    chosen, cnt = [], 0
    for u in null_units[:want_null]:
        chosen.append(u); cnt += len(u)
    for u in full_units:
        if cnt + len(u) > n_fact:
            continue
        chosen.append(u); cnt += len(u)
    facts = [f for u in chosen for f in u]
    # keep the very common practice fields more likely
    comp_extra = [f for f in comp if f.path[-1] in EXTRA_COMP]
    comp_main = [f for f in comp if f.path[-1] not in EXTRA_COMP]
    pool = rng.sample(comp_main, min(len(comp_main), n_comp))
    if rng.random() < 0.35 and comp_extra:
        pool[-1] = rng.choice(comp_extra)
    out = facts + pool
    rng.shuffle(out)
    # facts first-ish like practice (order mostly preserved: facts then computed, with some mixing)
    if rng.random() < 0.7:
        out = [f for f in out if f.path[0] != "computed"] + [f for f in out if f.path[0] == "computed"]
    return out, len(pool)


def gen_one(rid, rng, layout, name):
    if layout in NEW_LAYOUTS:
        return gen_one_v3(rid, rng, layout, name)
    doc = make_doc(rng)
    if layout == "ledger_long" and len(doc["lines"]) < 10:
        while len(doc["lines"]) < 10:
            doc = make_doc(rng)
    fields, n_comp = select_fields(doc, rng)
    rr = R(doc, rng)
    ctx = RENDER[layout](doc, rr)
    scanned = rng.random() < 0.3 and layout != "ocr_flat"
    if scanned:
        prot = [f.value for f in fields if isinstance(f.value, str)] + [l["desc"] for l in doc["lines"]]
        ctx = ocr_noise(ctx, rng, protect=prot)
    tags = {"src": name, "family": "invoice", "layout": layout, "schema_cx": "hard" if n_comp >= 5 else "medium",
            "modality": "image", "scanned": scanned}
    return build_record(rid, ctx, rng.choice(INV_QUESTIONS), fields, tags, rng, OBJ_DESC, ENUMS, NULLABLE)


# ================================================================= v3: new layouts + more computed fields
# Only NEW_LAYOUTS use this path (adapt_v3 / select_fields_v3); v1/v2 layouts keep their exact RNG stream.
SERVICE_ITEMS = [it for it in ITEMS if it[1].startswith("99")]
RETAIL_ITEMS = [it for it in ITEMS if it[4] <= 6000 and not it[1].startswith("99")]
TDS_SECTIONS = [("194J", 10), ("194J", 2), ("194C", 2), ("194C", 1), ("194H", 2)]
CURRENCIES = [("USD", "US Dollar", 82.0, 88.5), ("EUR", "Euro", 88.0, 97.0), ("GBP", "Pound Sterling", 103.0, 114.0),
              ("AED", "UAE Dirham", 22.3, 24.1)]
FOREIGN = [("Dubai", "United Arab Emirates"), ("Singapore", "Singapore"), ("Rotterdam", "Netherlands"), ("Houston", "United States"),
           ("Hamburg", "Germany"), ("Manchester", "United Kingdom"), ("Nairobi", "Kenya"), ("Colombo", "Sri Lanka")]
PORTS = ["Nhava Sheva (INNSA1)", "Mundra (INMUN1)", "Chennai Sea (INMAA1)", "Kolkata Sea (INCCU1)", "Air Cargo Complex Sahar (INBOM4)",
         "ICD Tughlakabad (INTKD6)", "Cochin Sea (INCOK1)", "Visakhapatnam Sea (INVTZ1)"]
CN_REASONS = ["Goods returned by buyer", "Rate difference", "Short supply", "Post-sale discount", "Damaged in transit",
              "Quantity difference"]


def _mk_line(rng, item, with_disc, igst, fx=1.0, zero=False):
    desc, hsn, uom, lo, hi, qk = item
    if qk == "kg":
        qty = round(rng.uniform(1, 400 if hi < 300 else 120), rng.choice([0, 1, 2]))
    elif hi > 20000:
        qty = rng.choice([1, 1, 1, 2, 2, 3, 4, 5, 6])
    elif hi > 2000:
        qty = rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
    else:
        qty = rng.choice([1, 2, 3, 4, 5, 6, 10, 12, 20, 24, 25, 50, 100, rng.randint(1, 500)])
    if uom == "MT":
        qty = rng.choice([1, 2, 3, 5, 8, 10, 12.5, 15])
    if qty == int(qty):
        qty = int(qty)
    rate = r2(rng.uniform(lo, hi) / fx)
    rate_g = 0 if zero else (rng.choice([5, 12, 18, 18, 18, 28]) if not hsn.startswith("99") else rng.choice([5, 12, 18, 18, 18]))
    disc = rng.choice([0, 0, 2, 5, 7.5, 10, 12, 15]) if with_disc else 0
    gross = r2(qty * rate)
    taxable = r2(gross * (1 - disc / 100))
    if taxable <= 0:
        taxable = gross
    half = r2(taxable * rate_g / 200)
    tax = r2(half * 2) if not igst else r2(taxable * rate_g / 100)
    return dict(desc=desc, hsn=hsn, uom=uom, qty=qty, rate=rate, disc=disc, gross=gross, taxable=taxable, gst=rate_g, tax=tax, half=half)


def _retotal(doc, rng, roundoff=True):
    L = doc["lines"]
    doc["taxable_total"] = r2(sum(l["taxable"] for l in L))
    doc["tax_total"] = r2(sum(l["tax"] for l in L))
    doc["cgst"] = r2(sum(l["half"] for l in L)) if not doc["igst"] else None
    exact = r2(doc["taxable_total"] + doc["tax_total"])
    doc["roundoff"] = r2(round(exact) - exact) if roundoff and rng.random() < 0.75 else 0.0
    doc["grand"] = r2(exact + doc["roundoff"])
    if doc["paid"]:
        doc["paid"] = r2(doc["grand"] * rng.choice([0.25, 0.3, 0.5, 0.2]))


def adapt_v3(doc, rng, layout):
    """Layout-specific state changes (all GT is computed from the adapted state)."""
    x = doc["v3"] = {"words": rng.random() < 0.6}
    fy = doc["inv_date"].year if doc["inv_date"].month >= 4 else doc["inv_date"].year - 1
    fy2 = f"{fy}-{(fy + 1) % 100:02d}"
    if layout == "einvoice_irn":
        x["irn"] = "".join(rng.choice("0123456789abcdef") for _ in range(64))
        x["ack_no"] = str(rng.choice([1, 2])) + str(rng.randint(10 ** 13, 10 ** 14 - 1))
        x["ack_date"] = doc["inv_date"] + dt.timedelta(days=rng.choice([0, 0, 0, 1]))
        x["ack_time"] = f"{rng.randint(9, 20):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
    elif layout == "thermal_retail":
        doc["lines"] = [_mk_line(rng, it, doc["with_disc"], doc["igst"]) for it in rng.sample(RETAIL_ITEMS, rng.randint(3, 12))]
        for k in ("consignee", "eway", "vehicle", "po", "so", "orig_no", "due", "bank", "paid"):
            doc[k] = None
        doc["revised"] = False
        doc["terms"] = None
        x["mode"] = rng.choice(["Cash", "UPI", "Card", "Paid by UPI"])
        x["bill_no"] = f"{rng.randint(1, 99):02d}/{rng.randint(10000, 99999)}"
        x["counter"] = f"POS-{rng.randint(1, 12)}"
        x["time"] = f"{rng.randint(9, 22):02d}:{rng.randint(0, 59):02d}"
        x["cashier"] = rng.choice(FIRSTS)
        doc["inv_no"] = x["bill_no"]
        _retotal(doc, rng)
    elif layout == "services_tds":
        doc["lines"] = [_mk_line(rng, it, doc["with_disc"], doc["igst"]) for it in rng.sample(SERVICE_ITEMS, rng.randint(1, 6))]
        doc["eway"] = doc["vehicle"] = None
        _retotal(doc, rng)
        sec, pct = rng.choice(TDS_SECTIONS)
        x["tds_sec"], x["tds_pct"] = sec, pct
        x["tds"] = r2(doc["taxable_total"] * pct / 100)
        x["rcm"] = "Yes" if rng.random() < 0.2 else "No"
        x["show_net"] = rng.random() < 0.5
    elif layout == "credit_note":
        x["note_type"] = "Credit Note" if rng.random() < 0.7 else "Debit Note"
        n = rng.randint(1, 999)
        x["note_no"] = rng.choice([f"CN/{fy2}/{n:04d}", f"CRN-{fy % 100}-{n:04d}", f"CN{n:05d}"]) if x["note_type"] == "Credit Note" \
            else rng.choice([f"DN/{fy2}/{n:04d}", f"DBN-{fy % 100}-{n:04d}", f"DN{n:05d}"])
        x["orig_inv"] = doc["inv_no"]
        x["orig_date"] = doc["inv_date"] - dt.timedelta(days=rng.randint(3, 60))
        x["reason"] = rng.choice(CN_REASONS)
        doc["inv_no"] = x["note_no"]
        doc["lines"] = [_mk_line(rng, it, doc["with_disc"], doc["igst"]) for it in rng.sample(ITEMS, rng.randint(1, 6))]
        for k in ("eway", "vehicle", "orig_no", "due", "paid", "so"):
            doc[k] = None
        doc["revised"] = False
        doc["terms"] = None
        _retotal(doc, rng)
    elif layout == "export_lut":
        code, cname, lo, hi = rng.choice(CURRENCIES)
        fxr = r2(rng.uniform(lo, hi))
        city, country = rng.choice(FOREIGN)
        b = doc["buyer"]
        b.update(city=city, state=None, code=None, gstin=None, pin=None, country=country,
                 addr=f"{rng.randint(1, 999)} {rng.choice(['Harbour Road', 'Commerce Street', 'Trade Centre', 'Industrial Park', 'Market Square'])}")
        doc["consignee"] = None
        doc["igst"] = True
        doc["lines"] = [_mk_line(rng, it, doc["with_disc"], True, fx=fxr, zero=True)
                        for it in rng.sample([i for i in ITEMS if not i[1].startswith("99")], rng.randint(2, 9))]
        doc["eway"] = doc["paid"] = None
        _retotal(doc, rng, roundoff=False)
        x.update(cur=code, cname=cname, fx=fxr, port=rng.choice(PORTS), country=country,
                 lut=f"AD{doc['seller']['code']}{rng.randint(10, 12):02d}{fy % 100:02d}{rng.randint(1000000, 9999999)}",
                 inr=float((Decimal(str(doc["grand"])) * Decimal(str(fxr))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)), show_inr=rng.random() < 0.5, incoterm=rng.choice(["FOB", "CIF", "CFR", "EXW"]))
        x["words"] = False
    return doc


def _words(doc):
    return amount_to_words(doc["grand"])


def _tax_lines_kv(doc, rr, sep):
    o = [f"Taxable Value{sep}{rr.n(doc['taxable_total'])}"]
    if doc["igst"]:
        o.append(f"IGST{sep}{rr.n(doc['tax_total'])}")
    else:
        o += [f"CGST{sep}{rr.n(doc['cgst'])}", f"SGST{sep}{rr.n(doc['cgst'])}"]
    if doc["roundoff"]:
        o.append(f"{rr.rng.choice(['Round Off', 'Rounding Adj.', 'R/Off'])}{sep}{doc['roundoff']:.2f}")
    o.append(f"{rr.rng.choice(['Total Invoice Value', 'Grand Total', 'Total Amount'])}{sep}{rr.cur}{rr.n(doc['grand'])}")
    if doc["paid"]:
        o += [f"Advance Received{sep}{rr.n(doc['paid'])}", f"Balance Payable{sep}{rr.n(r2(doc['grand'] - doc['paid']))}"]
    if doc["v3"]["words"]:
        o.append(rr.rng.choice(["Amount in words: ", "Total Invoice Value (in words): ", "In Words: "]) + _words(doc))
    return o


def _party_lines(p, title, rr, sep=": "):
    o = [title, f"Name{sep}{p['name']}", f"Address{sep}{p['addr']}, {p['city']}" + (f", {p['state']} - {p['pin']}" if p.get("pin") else f", {p.get('country', '')}"),
         f"GSTIN{sep}{p['gstin']}" if p.get("gstin") else f"GSTIN{sep}URP / Not Applicable"]
    if p.get("code"):
        o.append(f"State{sep}{p['state']}, Code {p['code']}")
    if rr.rng.random() < 0.5:
        o.append(f"Phone{sep}{p['phone']}")
    if rr.rng.random() < 0.5:
        o.append(f"Email{sep}{p['email']}")
    return o


def _items_table(doc, rr, code_label="HSN/SAC"):
    rng = rr.rng
    o = ["Sl " + " ".join(["Description", code_label, "Qty", "Unit", "Rate"] + (["Disc%"] if doc["with_disc"] else []) +
                         ["Taxable", "GST%", "Tax"])]
    for i, l in enumerate(doc["lines"], 1):
        nums = [l["hsn"], rr.q(l["qty"]), l["uom"], rr.n(l["rate"])] + ([f"{l['disc']:g}"] if doc["with_disc"] else []) + \
               [rr.n(l["taxable"]), f"{l['gst']}%", rr.n(l["tax"])]
        if rng.random() < 0.6:
            o.append(f"{i} {l['desc']} " + " ".join(nums))
        else:
            o += [f"{i} {l['desc']}", " ".join(nums)]
    return o


def _meta_v3(doc, rr):
    meta = _hdr_meta(doc, rr)
    return meta


def render_einvoice(doc, rr):
    rng = rr.rng
    s, b, c, x = doc["seller"], doc["buyer"], doc["consignee"], doc["v3"]
    o = [rng.choice(["e-Invoice", "TAX INVOICE (e-Invoice)", "e-INVOICE"]), s["name"]]
    irn_l = [f"IRN : {x['irn']}"] if rng.random() < 0.6 else ["IRN :", x["irn"]]
    ack = [f"Ack No. : {x['ack_no']}", f"Ack Date : {rr.d(x['ack_date'])} {x['ack_time']}" if rng.random() < 0.5 else f"Ack Date : {rr.d(x['ack_date'])}"]
    qr = rng.choice(["[QR CODE]", "<< Signed QR Code >>", "[e-Invoice QR Code - scan to verify]", "QR"])
    blk = irn_l + ack + [qr] if rng.random() < 0.6 else [qr] + ack + irn_l
    o += blk
    o += [f"{s['addr']}, {s['city']}, {s['state']} - {s['pin']}", f"GSTIN/UIN: {s['gstin']}", f"State Name : {s['state']}, Code : {s['code']}"]
    if rng.random() < 0.5:
        o.append(f"E-Mail : {s['email']}")
    for k, v in _meta_v3(doc, rr):
        o.append(f"{k} : {v}")
    o += ["Buyer (Bill to)"] + _party_block(b, rr)
    if c:
        o += ["Consignee (Ship to)"] + _party_block(c, rr)
    o.append(f"{rr.lb['pos']} : {_pos_txt(doc, rng, rr.pos_style)}")
    o += _items_table(doc, rr)
    o += _tax_lines_kv(doc, rr, rng.choice([" : ", "  "]))
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"{rr.lb['terms']} : {doc['terms']}")
    o += _bank_lines(doc, rr)
    o += [f"for {s['name']}", "Authorised Signatory", "This is a computer generated e-Invoice; IRN generated on the Invoice Registration Portal."]
    return "\n".join(o)


def render_thermal(doc, rr):
    rng = rr.rng
    s, b, x = doc["seller"], doc["buyer"], doc["v3"]
    W = rng.choice([32, 40, 42])
    c = lambda t: t.center(W).rstrip()  # noqa: E731
    dash = rng.choice(["-", "=", "."]) * W
    o = [c(s["name"]), c(f"{s['addr']}"), c(f"{s['city']}, {s['state']} - {s['pin']}"),
         c(f"GSTIN: {s['gstin']}"), c("TAX INVOICE"), dash,
         f"Bill No: {x['bill_no']}", f"Date: {rr.d(doc['inv_date'])}  {x['time']}", f"Counter: {x['counter']}  Cashier: {x['cashier']}",
         f"Cust: {b['name']}", f"{b['addr']}, {b['city']}", f"{b['state']} - {b['pin']}", f"Cust GSTIN: {b['gstin']}",
         f"{rr.lb['pos']}: {_pos_txt(doc, rng, rr.pos_style)}", dash,
         "Item / HSN", "MRP".rjust(9) + "Qty".rjust(9) + "Rate".rjust(10) + "Amt".rjust(W - 28 if W > 36 else 10), dash]
    for l in doc["lines"]:
        mrp = r2(l["rate"] * (1 + l["gst"] / 100))
        o.append(l["desc"])
        o.append(f"HSN {l['hsn']} GST {l['gst']}%" + (f" Disc {l['disc']:g}%" if l["disc"] else ""))
        o.append(rr.n(mrp).rjust(9) + f"{rr.q(l['qty'])} {l['uom']}".rjust(9) + rr.n(l["rate"]).rjust(10) + rr.n(l["taxable"]).rjust(12))
    o += [dash, f"Items: {len(doc['lines'])}", f"Taxable Amt{rr.n(doc['taxable_total']).rjust(W - 11)}"]
    o += ["GST SUMMARY", "GST%   Taxable     " + ("IGST" if doc["igst"] else "CGST      SGST")]
    for g in sorted({l["gst"] for l in doc["lines"]}):
        tv = r2(sum(l["taxable"] for l in doc["lines"] if l["gst"] == g))
        if doc["igst"]:
            o.append(f"{g:>3}%  {rr.n(tv):>10}  {rr.n(r2(sum(l['tax'] for l in doc['lines'] if l['gst'] == g))):>9}")
        else:
            h = rr.n(r2(sum(l["half"] for l in doc["lines"] if l["gst"] == g)))
            o.append(f"{g:>3}%  {rr.n(tv):>10}  {h:>8}  {h:>8}")
    o.append(f"Total GST{rr.n(doc['tax_total']).rjust(W - 9)}")
    if doc["roundoff"]:
        ro = f"{doc['roundoff']:.2f}"
        o.append("Round Off" + ro.rjust(W - 9))
    o += [dash, f"NET AMOUNT{(rr.cur + rr.n(doc['grand'])).rjust(W - 10)}", dash]
    if x["words"]:
        o.append(_words(doc))
    o.append(f"Payment Mode: {x['mode']}")
    o += [c("Thank you! Visit again"), c("Goods once sold will not be taken back")]
    return "\n".join(o)


def render_services(doc, rr):
    rng = rr.rng
    s, b, c, x = doc["seller"], doc["buyer"], doc["consignee"], doc["v3"]
    sep = rng.choice([": ", " : "])
    o = [s["name"], f"{s['addr']}, {s['city']}, {s['state']} - {s['pin']}", f"GSTIN{sep}{s['gstin']}  PAN{sep}{s['gstin'][2:12]}",
         rng.choice(["TAX INVOICE", "TAX INVOICE - SERVICES", "INVOICE FOR PROFESSIONAL SERVICES"])]
    for k, v in _meta_v3(doc, rr):
        o.append(f"{k}{sep}{v}")
    o.append(f"Whether tax is payable on reverse charge{sep}{x['rcm']}" if rng.random() < 0.5 else f"Reverse Charge{sep}{x['rcm']}")
    o += [""] + _party_lines(b, rng.choice(["Client", "Bill To", "Recipient of Service"]), rr, sep)
    if c:
        o += [""] + _party_lines(c, "Service Location", rr, sep)
    o.append(f"{rr.lb['pos']}{sep}{_pos_txt(doc, rng, rr.pos_style)}")
    o += [""] + _items_table(doc, rr, code_label="SAC")
    o += [""] + _tax_lines_kv(doc, rr, sep)
    if x["rcm"] == "Yes":
        o.append("Note: GST on the above services is payable by the recipient under reverse charge.")
    o.append(f"Less: TDS u/s {x['tds_sec']} @ {x['tds_pct']}% on taxable value{sep}{rr.n(x['tds'])}")
    if x["show_net"]:
        o.append(f"Net Amount Receivable{sep}{rr.n(r2(doc['grand'] - x['tds']))}")
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"{rr.lb['terms']}{sep}{doc['terms']}")
    o += _bank_lines(doc, rr)
    o += [f"For {s['name']}", rng.choice(["Partner", "Proprietor", "Authorised Signatory"])]
    return "\n".join(o)


def render_credit_note(doc, rr):
    rng = rr.rng
    s, b, c, x = doc["seller"], doc["buyer"], doc["consignee"], doc["v3"]
    sep = rng.choice([": ", " : ", "  "])
    o = [x["note_type"].upper() if rng.random() < 0.6 else x["note_type"], s["name"], f"{s['addr']}, {s['city']}, {s['state']} - {s['pin']}",
         f"GSTIN{sep}{s['gstin']}", f"{x['note_type']} No{sep}{x['note_no']}", f"{x['note_type']} Date{sep}{rr.d(doc['inv_date'])}",
         f"{rng.choice(['Against Invoice No', 'Original Invoice No', 'Ref. Invoice No'])}{sep}{x['orig_inv']}",
         f"{rng.choice(['Original Invoice Date', 'Invoice Dated', 'Ref. Invoice Date'])}{sep}{rr.d(x['orig_date'])}",
         f"Reason{sep}{x['reason']}"]
    if doc["po"]:
        o.append(f"{rr.lb['po']}{sep}{doc['po']}")
    o += [""] + _party_lines(b, rng.choice(["Issued To", "Buyer", "Party"]), rr, sep)
    if c:
        o += [""] + _party_lines(c, "Consignee", rr, sep)
    o.append(f"{rr.lb['pos']}{sep}{_pos_txt(doc, rng, rr.pos_style)}")
    o += [""] + _items_table(doc, rr)
    o += [""] + _tax_lines_kv(doc, rr, sep)
    o += _bank_lines(doc, rr)
    o += [f"For {s['name']}", "Authorised Signatory",
          f"This {x['note_type'].lower()} is issued under Section 34 of the CGST Act, 2017."]
    return "\n".join(o)


def render_export(doc, rr):
    rng = rr.rng
    s, b, x = doc["seller"], doc["buyer"], doc["v3"]
    sep = rng.choice([": ", " : "])
    cn = lambda v: f"{x['cur']} {rr.n(v)}"  # noqa: E731
    o = [rng.choice(["EXPORT INVOICE", "TAX INVOICE (EXPORT)", "COMMERCIAL INVOICE"]),
         "SUPPLY MEANT FOR EXPORT UNDER LETTER OF UNDERTAKING WITHOUT PAYMENT OF INTEGRATED TAX",
         s["name"], f"{s['addr']}, {s['city']}, {s['state']} - {s['pin']}", f"GSTIN{sep}{s['gstin']}  IEC{sep}{s['gstin'][2:12]}"]
    for k, v in _meta_v3(doc, rr):
        o.append(f"{k}{sep}{v}")
    o += [f"LUT ARN{sep}{x['lut']}", f"Port of Loading{sep}{x['port']}", f"Country of Final Destination{sep}{x['country']}",
          f"Terms of Delivery{sep}{x['incoterm']}", f"Currency{sep}{x['cur']} ({x['cname']})",
          f"Exchange Rate{sep}1 {x['cur']} = INR {x['fx']:.2f}"]
    o += ["", "Consignee / Buyer", b["name"], f"{b['addr']}, {b['city']}", b["country"]]
    if rng.random() < 0.5:
        o.append(f"Email{sep}{b['email']}")
    o += ["", "Sl " + " ".join(["Description", "HSN", "Qty", "Unit", f"Rate ({x['cur']})"] + (["Disc%"] if doc["with_disc"] else []) +
                              [f"Amount ({x['cur']})", "IGST%"])]
    for i, l in enumerate(doc["lines"], 1):
        o.append(f"{i} {l['desc']} {l['hsn']} {rr.q(l['qty'])} {l['uom']} {rr.n(l['rate'])}" +
                 (f" {l['disc']:g}" if doc["with_disc"] else "") + f" {rr.n(l['taxable'])} 0%")
    o += ["", f"Total FOB Value{sep}{cn(doc['taxable_total'])}", f"IGST{sep}{cn(0)} (LUT)", f"Invoice Total{sep}{cn(doc['grand'])}"]
    if x["show_inr"]:
        o.append(f"Invoice Total in INR{sep}{rr.n(x['inr'])}")
    if doc["terms"] and not getattr(rr, "terms_done", False):
        o.append(f"{rr.lb['terms']}{sep}{doc['terms']}")
    o += _bank_lines(doc, rr)
    o += ["Declaration: We declare that this invoice shows the actual price of the goods described and that all particulars are true and correct.",
          f"For {s['name']}", "Authorised Signatory"]
    return "\n".join(o)


def render_two_col(doc, rr):
    """Two-column page read by OCR row by row: each output line = left cell + gap + right cell."""
    rng = rr.rng
    s, b, c = doc["seller"], doc["buyer"], doc["consignee"]
    left = [s["name"], f"{s['addr']}, {s['city']}", f"{s['state']} - {s['pin']}", f"GSTIN/UIN: {s['gstin']}", "",
            rng.choice(["Buyer (Bill to)", "Billed To", "Customer"])] + _party_block(b, rr)
    if c:
        left += ["", rng.choice(["Consignee (Ship to)", "Shipped To"])] + _party_block(c, rr)
    right = [("REVISED " if doc["revised"] else "") + rng.choice(["TAX INVOICE", "GST INVOICE"]), ""]
    for k, v in _meta_v3(doc, rr):
        right.append(f"{k}: {v}")
    right.append(f"{rr.lb['pos']}: {_pos_txt(doc, rng, rr.pos_style)}")
    o = []
    gapw = rng.choice([4, 8, 14])
    for i in range(max(len(left), len(right))):
        l = left[i] if i < len(left) else ""
        r = right[i] if i < len(right) else ""
        o.append((l.ljust(44) + " " * gapw + r).rstrip() if rng.random() < 0.7 else (l + " " * gapw + r).strip())
    o += [""] + _items_table(doc, rr)
    tl = _tax_lines_kv(doc, rr, ": ")
    words = [t for t in tl if t.endswith(" Only")]
    tl = [t for t in tl if not t.endswith(" Only")]
    lb = _bank_lines(doc, rr) + words
    if doc["terms"] and not getattr(rr, "terms_done", False):
        lb.append(f"{rr.lb['terms']}: {doc['terms']}")
    o.append("")
    for i in range(max(len(lb), len(tl))):
        l = lb[i] if i < len(lb) else ""
        r = tl[i] if i < len(tl) else ""
        o.append((l.ljust(60) + "   " + r).rstrip())
    o += [f"for {s['name']}", "Authorised Signatory"]
    return "\n".join(o)


RENDER.update({"einvoice_irn": render_einvoice, "thermal_retail": render_thermal, "services_tds": render_services,
               "credit_note": render_credit_note, "export_lut": render_export, "two_col_ocr": render_two_col})
ENUMS.update({"note_type": ["Credit Note", "Debit Note"], "reverse_charge": ["Yes", "No"]})


def _avg2(vals):
    """Mean rounded half-up to 2 dp from exact paise; None on an exact half-paisa tie."""
    cents = [int(round(v * 100)) for v in vals]
    q, r = divmod(sum(cents), len(cents))
    if 2 * r == len(cents):
        return None
    return (q + (1 if 2 * r > len(cents) else 0)) / 100


def computed_fields_v3(doc, rng):
    L = doc["lines"]
    x = doc["v3"]
    out = []
    a = out.append
    rates = sorted({l["gst"] for l in L})
    rt = rng.choice(rates)
    a(Field(("computed", rng.choice([f"taxable_value_at_{rt}_percent", f"taxable_in_{rt}_percent_slab"])), "number",
            f"Sum of the taxable values of lines taxed at {rt}%; 0 if none." + NUM, r2(sum(l["taxable"] for l in L if l["gst"] == rt))))
    rt2 = rng.choice(rates + [rng.choice([5, 12, 18, 28])])
    a(Field(("computed", rng.choice([f"gst_amount_at_{rt2}_percent", f"tax_in_{rt2}_percent_slab"])), "number",
            f"Total GST (CGST + SGST, or IGST) charged on lines in the {rt2}% slab; 0 if none." + NUM, r2(sum(l["tax"] for l in L if l["gst"] == rt2))))
    if not doc["igst"]:
        a(Field(("computed", f"cgst_at_{rt}_percent"), "number", f"Total CGST on lines taxed at {rt}%; 0 if none." + NUM,
                r2(sum(l["half"] for l in L if l["gst"] == rt))))
    a(Field(("computed", rng.choice([f"lines_at_{rt}_percent", f"count_of_{rt}_percent_lines"])), "integer",
            f"Number of lines taxed at {rt}%." + INT, sum(1 for l in L if l["gst"] == rt)))
    a(Field(("computed", rng.choice(["lines_with_discount", "count_discounted_lines"])), "integer",
            "Number of line items that carry a discount; 0 if none." + INT, sum(1 for l in L if l["disc"])))
    avg = _avg2([l["taxable"] for l in L])
    if avg is not None:
        a(Field(("computed", rng.choice(["average_line_value", "avg_taxable_per_line"])), "number",
                "Average taxable value per line item, rounded to 2 decimals." + NUM, avg))
    u = rng.choice(sorted({l["uom"] for l in L}))
    qsum = sum((Decimal(str(l["qty"])) for l in L if l["uom"] == u), Decimal(0))
    a(Field(("computed", f"total_quantity_{re.sub(r'[^a-z]', '', u.lower())}"), "number",
            f"Total quantity across all lines whose unit is {u}." + NUM, float(qsum)))
    if doc["v3"].get("cur") is None:
        a(Field(("computed", rng.choice(["round_off_amount", "rounding_adjustment"])), "number",
                "Round-off adjustment applied to reach the invoice total (negative if the total was rounded down); 0 if none." + NUM,
                doc["roundoff"] or 0.0))
    thr = rng.choice([1000, 5000, 10000, 25000, 50000])
    if all(l["taxable"] != thr for l in L):
        a(Field(("computed", f"lines_below_{thr // 1000}k"), "integer", f"Number of lines with a taxable value of less than {thr_txt(thr)}." + INT,
                sum(1 for l in L if l["taxable"] < thr)))
    mt = max(l["tax"] for l in L)
    if sum(1 for l in L if l["tax"] == mt) == 1 and mt > 0:
        a(Field(("computed", rng.choice(["highest_line_gst_amount", "max_tax_on_a_line"])), "number",
                "Largest GST amount charged on any single line." + NUM, mt))
    if "tds" in x:
        a(Field(("computed", rng.choice(["net_after_tds", "amount_receivable_after_tds"])), "number",
                "Invoice total minus the TDS amount deducted." + NUM, r2(doc["grand"] - x["tds"])))
    if "fx" in x:
        a(Field(("computed", rng.choice(["invoice_total_inr", "inr_equivalent_total"])), "number",
                "Invoice total converted to INR at the stated exchange rate, rounded to 2 decimals." + NUM, x["inr"]))
    return out


def extra_facts_v3(doc, layout):
    x = doc["v3"]
    F = [Field((("amount_in_words",)), "string", "Invoice total in words exactly as printed.", _words(doc) if x["words"] else None)]
    if layout == "einvoice_irn":
        F += [Field(("irn",), "string", "Invoice Reference Number (IRN) exactly as printed (64 characters).", x["irn"]),
              Field(("ack_number",), "string", "e-Invoice acknowledgement number as a string of digits.", x["ack_no"]),
              Field(("ack_date",), "string", "e-Invoice acknowledgement date, ISO 8601 (YYYY-MM-DD).", x["ack_date"].isoformat())]
    elif layout == "services_tds":
        F += [Field(("tds_amount",), "number", "TDS amount deducted, as printed." + NUM, x["tds"]),
              Field(("tds_section",), "string", "Income-tax section under which TDS is deducted, e.g. as printed after u/s.", x["tds_sec"]),
              Field(("reverse_charge",), "string", "Whether tax is payable on reverse charge: Yes or No.", x["rcm"])]
    elif layout == "credit_note":
        F += [Field(("note_type",), "string", "Whether this document is a Credit Note or a Debit Note.", x["note_type"]),
              Field(("original_invoice_date",), "string", "Date of the original invoice this note refers to, ISO 8601 (YYYY-MM-DD).", x["orig_date"].isoformat()),
              Field(("reason",), "string", "Reason for issuing the note exactly as printed.", x["reason"])]
    elif layout == "export_lut":
        F += [Field(("currency",), "string", "Three-letter currency code of the invoice amounts.", x["cur"]),
              Field(("exchange_rate",), "number", "INR per unit of the invoice currency, as stated." + NUM, x["fx"]),
              Field(("port_of_loading",), "string", "Port of loading exactly as printed.", x["port"]),
              Field(("lut_arn",), "string", "LUT ARN exactly as printed.", x["lut"]),
              Field(("destination_country",), "string", "Country of final destination.", x["country"])]
    elif layout == "thermal_retail":
        F += [Field(("cashier",), "string", "Cashier name as printed.", x["cashier"]),
              Field(("item_count",), "integer", "Number of items on the bill." + INT, len(doc["lines"]))]
    return F


def _fix_facts_v3(fields, doc, layout):
    """Re-word/replace the generic invoice facts where the layout makes them wrong or ambiguous."""
    x, out = doc["v3"], []
    for f in fields:
        d = f.desc
        if layout == "credit_note":
            if d.startswith("The number of this invoice"):
                f = Field(("note_number",), "string",
                          "The number of this credit/debit note exactly as printed (not the original invoice number).", x["note_no"])
            elif d.startswith("Invoice date in ISO"):
                f = Field(("note_date",), "string", "Date of this credit/debit note in ISO 8601 format (YYYY-MM-DD).", doc["inv_date"].isoformat())
            elif d.startswith("If this is a revised invoice"):
                f = Field(("original_invoice_number",), "string", "Number of the original invoice this note refers to, exactly as printed.", x["orig_inv"])
        if layout == "export_lut" and d.startswith("Place of supply"):
            continue  # export: no Indian place of supply printed (buyer state/PIN/GSTIN are None in state -> null GT)
        out.append(f)
    return out


def select_fields_v3(doc, rng, layout):
    out, _ = select_fields(doc, rng)
    out = _fix_facts_v3(out, doc, layout)
    xf = extra_facts_v3(doc, layout)
    rng.shuffle(xf)
    names = {f.path for f in out}
    out += [f for f in xf[:rng.randint(1, 3)] if f.path not in names]
    new = computed_fields_v3(doc, rng)
    seen, uniq = set(f.path[-1] for f in out), []
    for f in new:
        if f.path[-1] not in seen:
            seen.add(f.path[-1]); uniq.append(f)
    old_comp = [f for f in out if f.path[0] == "computed"]
    k = min(len(uniq), rng.randint(2, 5))
    drop = {id(f) for f in rng.sample(old_comp, min(len(old_comp), max(0, k - 2)))}
    res = [f for f in out if id(f) not in drop] + rng.sample(uniq, k)
    if rng.random() < 0.7:
        res = [f for f in res if f.path[0] != "computed"] + [f for f in res if f.path[0] == "computed"]
    else:
        rng.shuffle(res)
    return res, sum(1 for f in res if f.path[0] == "computed")


def gen_one_v3(rid, rng, layout, name):
    doc = adapt_v3(make_doc(rng), rng, layout)
    fields, n_comp = select_fields_v3(doc, rng, layout)
    rr = R(doc, rng)
    ctx = RENDER[layout](doc, rr)
    scanned = rng.random() < 0.3 and layout not in ("two_col_ocr",)
    if scanned:
        prot = [f.value for f in fields if isinstance(f.value, str)] + [l["desc"] for l in doc["lines"]]
        ctx = ocr_noise(ctx, rng, protect=prot)
    tags = {"src": name, "family": "invoice", "layout": layout, "schema_cx": "hard" if n_comp >= 5 else "medium",
            "modality": "image", "scanned": scanned}
    return build_record(rid, ctx, rng.choice(INV_QUESTIONS), fields, tags, rng, OBJ_DESC, ENUMS, NULLABLE)


def main(argv=None, gen=gen_one, train_layouts=TRAIN_LAYOUTS, dev_layout=DEV_LAYOUT, family="invoice"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "dev"], default="train")
    ap.add_argument("--layouts", default=None, help="comma list of train layouts to rotate through (default: all train layouts)")
    a = ap.parse_args(argv)
    lays = [x.strip() for x in a.layouts.split(",") if x.strip()] if a.layouts else list(train_layouts)
    bad = [x for x in lays if x not in train_layouts]
    if bad:
        ap.error(f"unknown train layouts {bad}; choose from {train_layouts}")
    outdir = ROOT / "data" / ("pool" if a.split == "train" else "dev")
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{a.out}.jsonl"
    base = (a.seed * 1_000_003) + (0 if a.split == "train" else 7_000_000_000)
    with open(path, "w") as fh:
        for i in range(a.n):
            rng = random.Random(base + i)
            rng.random()  # reserved draw (keeps per-record streams aligned across splits)
            layout = dev_layout if a.split == "dev" else lays[i % len(lays)]
            row = gen(f"{a.out}-{i:05d}", rng, layout, a.out)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {a.n} rows -> {path}")


if __name__ == "__main__":
    main()
