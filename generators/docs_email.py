"""Synthetic order email threads (layout order_thread) for structured extraction.

The thread is generated from an explicit event list; every GT value (final state + computed figures) is computed in code
from that state. Styles (train): rfq_amend, po_reissue, renegotiate, reschedule; v3: multiparty, inline_reply, hinglish, html_export,
partial_quote, attach_table (see V3_STYLES).  Held-out style (dev only): forwarded
(the whole chain arrives as one forwarded/quoted mail, newest first, with mixed events).

  python generators/docs_email.py --n 2500 --seed 1 --out email_v1 --split train
  python generators/docs_email.py --n 150 --seed 9001 --out email_dev --split dev
"""
import argparse, json, random, sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.docgen import Field, make_record, inr, MONTHS  # noqa: E402

# ----------------------------------------------------------------------------------------------- catalogs
FIRST = ["Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Krishna", "Ishaan", "Rohan", "Kabir", "Ananya",
         "Diya", "Aadhya", "Saanvi", "Pari", "Myra", "Anika", "Kavya", "Meera", "Priya", "Neha", "Pooja", "Sneha", "Ritu",
         "Rahul", "Amit", "Sanjay", "Vikram", "Suresh", "Ramesh", "Mahesh", "Rajesh", "Deepak", "Manoj", "Harish", "Gaurav",
         "Nikhil", "Varun", "Karthik", "Prakash", "Lakshmi", "Bhavini", "Leena", "Krisha", "Yashica", "Sathvik", "Oni",
         "Dipta", "Irya", "Maanas", "Tanvi", "Shreya", "Pallavi", "Swati", "Nandini", "Divya", "Farhan", "Imran", "Zoya",
         "Harpreet", "Gurpreet", "Jaspreet", "Anil", "Sunil", "Venkat", "Srinivas", "Murali", "Gopal", "Hemant", "Jatin",
         "Kunal", "Mitali", "Radhika", "Shalini", "Tushar", "Uday", "Yogesh", "Zubin", "Aparna", "Chitra", "Esha", "Gita"]
LAST = ["Sharma", "Verma", "Gupta", "Agarwal", "Mehta", "Shah", "Patel", "Desai", "Joshi", "Kulkarni", "Deshpande", "Iyer",
        "Iyengar", "Nair", "Menon", "Pillai", "Reddy", "Rao", "Naidu", "Chowdhury", "Banerjee", "Mukherjee", "Das", "Ghosh",
        "Bose", "Sen", "Singh", "Chauhan", "Rathore", "Yadav", "Mishra", "Tiwari", "Pandey", "Dubey", "Saxena", "Kapoor",
        "Malhotra", "Khanna", "Bhatia", "Sethi", "Arora", "Gill", "Sandhu", "Brar", "Kaur", "Jain", "Bansal", "Goel",
        "Mittal", "Khan", "Siddiqui", "Qureshi", "Fernandes", "D'Souza", "Pinto", "Rodrigues", "Sachdeva", "Radhakrishnan",
        "Balay", "Dada", "Ganesh", "Issac", "Mitter", "Gaba", "Hegde", "Shetty", "Kamath", "Bhat", "Patil", "Pawar",
        "Jadhav", "Shinde", "Gaikwad", "Thakur", "Rawat", "Negi", "Bisht", "Trivedi", "Vyas", "Dave", "Parikh", "Modi"]
CO_STEMS = ["Shree Ganesh", "Mahalaxmi", "Balaji", "Sai Krupa", "Annapurna", "Vrindavan", "Lodha", "Unnati", "Modi", "Menon",
            "Swastik", "Kutch", "Mundra", "Sidhivinayak", "Gayatri", "Om Sai", "Jai Hind", "Bharat", "Trishul", "Navya",
            "Godavari", "Kaveri", "Narmada", "Himalaya", "Sahyadri", "Deccan", "Coromandel", "Malabar", "Konark", "Ajanta",
            "Ellora", "Indus", "Saraswati", "Ganga", "Yamuna", "Shivam", "Pragati", "Samruddhi", "Vardhman", "Kalyani",
            "Siddhi", "Rasmun", "Pillay", "Malhotra", "Agarwal", "Sethi", "Jindal", "Thirupur", "Coimbatore", "Rajhans",
            "Surya", "Chandra", "Neelkanth", "Aravali", "Vindhya", "Nilgiri", "Kesari", "Tirupati", "Sagar", "Utkal"]
CO_SECT = ["Foods", "Metals", "Steels", "Textiles", "Polymers", "Plastics", "Electricals", "Engineering", "Agro", "Pharma",
           "Healthcare", "Constructions", "Infra", "Ceramics", "Auto Components", "Chemicals", "Paper", "Packaging",
           "Technologies", "Garments", "Dyes", "Granites", "Builders", "Developers", "Electronics", "Energy", "Logistics"]
CO_SUFFIX_BUY = ["Pvt Ltd", "Private Limited", "Industries", "Pvt. Ltd.", "LLP", "Ltd", "Enterprises"]
CO_SUFFIX_SUP = ["Traders", "Supplies", "Distributors", "Industries", "Agencies", "Corporation", "Sales", "& Co."]
CITIES = ["Mumbai", "Pune", "Nagpur", "Nashik", "Aurangabad", "Ahmedabad", "Surat", "Vadodara", "Rajkot", "Jaipur", "Udaipur",
          "Jodhpur", "New Delhi", "Gurugram", "Noida", "Faridabad", "Ghaziabad", "Lucknow", "Kanpur", "Varanasi", "Agra",
          "Chandigarh", "Ludhiana", "Amritsar", "Jalandhar", "Dehradun", "Bhopal", "Indore", "Raipur", "Patna", "Ranchi",
          "Kolkata", "Bhubaneswar", "Guwahati", "Hyderabad", "Warangal", "Visakhapatnam", "Vijayawada", "Bengaluru",
          "Mysuru", "Mangaluru", "Hubballi", "Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem", "Kochi",
          "Thiruvananthapuram", "Kozhikode", "Goa", "Belagavi", "Jamshedpur", "Siliguri", "Hosur", "Tiruppur"]
# (description, unit, lo, hi)
ITEMS = [
    ("Legal Consultation & Agreement Drafting", "Hrs", 2500, 9000), ("Glyphosate 41% SL Herbicide", "Ltr", 300, 650),
    ("Packaged Drinking Water 1L (Case of 12)", "Box", 120, 220), ("IV Cannula 20G with Injection Port", "Nos", 15, 45),
    ("Turmeric Powder Curcumin 3%", "Kg", 150, 400), ("Fabric Dyeing Job Work Reactive Shades", "Kg", 50, 140),
    ("Back Office Data Entry Services", "Hrs", 120, 400), ("Tally Prime Silver Single User Perpetual License", "Nos", 18000, 24000),
    ("HDPE Plastic Pallet 1200x1000mm", "Nos", 1800, 3800), ("Paracetamol Tablets IP 500mg (10x10 Strips)", "Box", 180, 350),
    ("Soil Testing Report NPK & Micronutrients", "Nos", 350, 900), ("Pneumatic Cylinder 50mm Bore x 100mm Stroke ISO 15552", "Nos", 2800, 4500),
    ("Neem Coated Urea 45kg Bag", "Bag", 240, 300), ("Red Clay Bricks 9x4x3 inch First Class", "Nos", 6, 12),
    ("Toor Dal Unpolished", "Kg", 100, 170), ("ISI Marked Safety Helmet with Ratchet", "Nos", 150, 320),
    ("PPC Cement IS 1489 50kg Bag", "Bag", 330, 420), ("Copper Armoured Cable 3.5C x 25 sqmm XLPE", "Mtr", 900, 1600),
    ("Copper Bonded Earthing Electrode 3m x 17.2mm", "Nos", 2800, 5200), ("Structured LAN Cabling Cat6 per Node incl. I/O Box", "Nos", 1400, 3200),
    ("Cuplock Scaffolding Rental per Set", "Set", 800, 2600), ("MCCB 250A 4 Pole 36kA Thermal Magnetic", "Nos", 14000, 26000),
    ("Wildcard SSL Certificate 1 Year", "Nos", 9000, 32000), ("Distribution Transformer 250kVA 11/0.433kV Oil Cooled", "Nos", 180000, 320000),
    ("ERP Implementation and Customisation", "Job", 150000, 600000), ("Electrical Wiring Installation Work for Office Premises", "Job", 80000, 400000),
    ("Green Cardamom 7mm Bold", "Kg", 1800, 3200), ("On-Grid Solar Inverter 10kW Three Phase", "Nos", 75000, 160000),
    ("4MP IP Dome Camera with IR 30m", "Nos", 2200, 5200), ("Search Engine Optimisation Monthly Retainer", "Month", 18000, 65000),
    ("Refined Sunflower Oil 15L Tin", "Tin", 1500, 2300), ("Housekeeping Manpower Services per Person", "Month", 14000, 22000),
    ("Vitrified Floor Tiles 600x600mm", "Box", 520, 980), ("TMT Steel Bar Fe500D 12mm", "Kg", 55, 78),
    ("Binding Wire Annealed 18 Gauge", "Kg", 70, 105), ("A4 Copier Paper 75 GSM (500 Sheets)", "Ream", 210, 320),
    ("Compatible Toner Cartridge 88A", "Nos", 650, 1500), ("Nitrile Examination Gloves Powder Free (Box of 100)", "Box", 280, 520),
    ("Surgical Face Mask 3 Ply (Box of 50)", "Box", 60, 180), ("Jute Shopping Bag with Handle", "Nos", 35, 95),
    ("Bath Towel Cotton 500 GSM", "Nos", 180, 420), ("Drip Irrigation Inline Lateral 16mm", "Mtr", 8, 18),
    ("Alphonso Mango Pulp Canned 850g", "Tin", 120, 210), ("Linear Workstation with Pedestal", "Set", 9000, 18000),
    ("Perforated Cable Tray 300mm x 50mm x 2mm", "Mtr", 450, 900), ("Sticky Notes 3x3 inch (100 Sheets)", "Pad", 25, 70),
    ("Mortise Lock with Handle Set", "Set", 900, 2200), ("Passenger Lift AMC", "Month", 2500, 6500),
    ("Shirting Fabric Cotton Poly Blend", "Mtr", 140, 320), ("Basmati Rice 1121 Sella", "Kg", 85, 140),
    ("Ductile Iron Pipe K9 150mm", "Mtr", 1700, 2900), ("PVC Conduit Pipe 25mm Medium Gauge", "Mtr", 28, 60),
    ("LED Panel Light 2x2 ft 36W", "Nos", 750, 1600), ("Ceiling Fan 1200mm BEE 5 Star", "Nos", 2300, 4200),
    ("Industrial Exhaust Fan 24 inch", "Nos", 3800, 7800), ("Office Chair High Back Mesh", "Nos", 4500, 11000),
    ("Hand Sanitizer 5L Can", "Can", 650, 1300), ("Floor Cleaning Liquid 5L", "Can", 280, 650),
    ("Annual Fire Extinguisher Refilling ABC 6kg", "Nos", 450, 900), ("Wooden Packing Crate Heat Treated", "Nos", 900, 2400),
    ("Corrugated Box 5 Ply 18x12x12 inch", "Nos", 28, 65), ("Stretch Wrap Film 23 Micron 500mm", "Roll", 380, 720),
    ("Hydraulic Oil ISO VG 68 (20L)", "Bucket", 2400, 4200), ("Ball Bearing 6205 2RS", "Nos", 85, 240),
    ("Welding Electrode E6013 3.15mm", "Pkt", 450, 820), ("GI Sheet 0.5mm Corrugated", "Sheet", 650, 1200),
    ("Tarpaulin HDPE 18x24 ft", "Nos", 1100, 2400), ("Diesel Generator AMC 125kVA", "Month", 6000, 14000),
    ("Cloud Server Hosting 8 vCPU 32GB", "Month", 9000, 26000), ("Website Redesign and Maintenance", "Job", 45000, 180000),
    ("Chartered Accountant Audit Fees", "Job", 35000, 150000), ("Recruitment Services per Hire", "Nos", 15000, 60000),
]


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def company(rng, buyer=True):
    return f"{rng.choice(CO_STEMS)} {rng.choice(CO_SECT)} {rng.choice(CO_SUFFIX_BUY if buyer else CO_SUFFIX_SUP)}"


def email_of(name, comp, rng):
    f, l = name.lower().split(" ", 1)
    l = l.replace("'", "").replace(" ", "")
    dom = comp.split()[0].lower().replace("'", "")
    if len(comp.split()) > 1 and comp.split()[0] in ("Shree", "Sai", "Om", "Jai"):
        dom = (comp.split()[0] + comp.split()[1]).lower()
    tld = rng.choice([".in", ".in", ".com", ".co.in"])
    return rng.choice([f"{f}.{l}@{dom}{tld}", f"{f}@{dom}{tld}", f"{f[0]}{l}@{dom}{tld}"])


def phone(rng):
    return f"+91 {rng.choice('6789')}{rng.randint(1000, 9999)} {rng.randint(10000, 99999)}"


def num(x):
    x = round(x + 0.0, 2)
    return int(x) if x == int(x) else x


def price_for(lo, hi, rng):
    p = rng.uniform(lo, hi)
    if rng.random() < 0.35:
        return float(round(p))
    return round(p, 2)


# ----------------------------------------------------------------------------------------------- date styles
def make_fmt(rng):
    style = rng.choice(["long", "long_pad", "dmy_slash", "dd_mon", "mon_d_y", "dmy_dash_mon"])

    def body(d):
        if style == "long":
            return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
        if style == "long_pad":
            return f"{d.day:02d} {MONTHS[d.month - 1]} {d.year}"
        if style == "dmy_slash":
            return f"{d.day:02d}/{d.month:02d}/{d.year}"
        if style == "dd_mon":
            return f"{d.day:02d} {MONTHS[d.month - 1][:3]} {d.year}"
        if style == "dmy_dash_mon":
            return f"{d.day:02d}-{MONTHS[d.month - 1][:3]}-{d.year}"
        return f"{MONTHS[d.month - 1][:3]} {d.day:02d}, {d.year}"

    hstyle = rng.choice(["same", "same_time", "rfc", "mon_time"])

    def header(dt):
        if hstyle == "same":
            return body(dt.date())
        if hstyle == "same_time":
            return f"{body(dt.date())} {dt.hour:02d}:{dt.minute:02d}"
        if hstyle == "rfc":
            wd = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][dt.weekday()]
            return f"{wd}, {dt.day} {MONTHS[dt.month - 1][:3]} {dt.year} {dt.hour:02d}:{dt.minute:02d}"
        return f"{MONTHS[dt.month - 1][:3]} {dt.day}, {dt.year}, {dt.hour:02d}:{dt.minute:02d}"

    return body, header


# ----------------------------------------------------------------------------------------------- thread state
class Thread:
    def __init__(self, rng, style):
        self.rng, self.style = rng, style
        r = rng
        self.buyer, self.bco = person(r), company(r, True)
        self.sup, self.sco = person(r), company(r, False)
        while self.sco.split()[0] == self.bco.split()[0]:
            self.sco = company(r, False)
        self.bmail, self.smail = email_of(self.buyer, self.bco, r), email_of(self.sup, self.sco, r)
        self.bphone = phone(r) if r.random() < 0.65 else None
        self.sphone = phone(r) if r.random() < 0.4 else None
        self.city = r.choice(CITIES)
        self.formal = r.random() < 0.4
        self.fd, self.fh = make_fmt(r)
        self.cur = r.choice(["Rs. ", "Rs. ", "Rs.", "INR ", "₹"])
        self.numstyle = r.choice(["indian", "indian", "western"])
        self.sep = r.choice(["\n\n---\n\n", "\n\n\n", "\n\n________________________________\n\n", "\n\n-----\n\n"])
        self.quote_prob = r.choice([0.0, 0.3, 0.6])
        start = date(2026, 1, 5) + timedelta(days=r.randint(0, 320))
        self.now = datetime(start.year, start.month, start.day, r.randint(9, 11), r.choice([5, 10, 12, 15, 30, 40, 48]))
        n = r.randint(3, 7)
        picks = r.sample(ITEMS, n)
        self.items = []
        for d, u, lo, hi in picks:
            q = r.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50, 60, 75, 100, 120, 150, 200, 250, 500])
            if hi > 50000:
                q = r.choice([1, 1, 2, 3, 4, 5])
            if u in ("Hrs",):
                q = r.choice([5, 8, 10, 16, 20, 25, 40, 60])
            if u == "Month":
                q = r.choice([1, 3, 6, 12])
            p = price_for(lo, hi, r)
            self.items.append(dict(desc=d, unit=u, qty=q, qp=p, qq=q, price=p, cancelled=False, cval=0.0))
        # unique top price guaranteed later by tiny nudge
        self.qt = f"QT-{r.randint(1000, 9999)}" if r.random() < 0.88 else None
        self.adv = r.choice([None, None, None, 10, 20, 25, 30, 50])
        self.net = r.choice(["Net 30", "Net 45", "Net 15", "Net 60", "Due on receipt", "30 days from invoice"])
        self.adv_stated = self.adv is not None
        self.po_year = self.now.year
        self.po = None
        self.po_cancelled = None
        self.po_date = None
        self.deliv_initial = None  # set only when revised
        self.deliv = None
        self.emails = []
        self.events = []
        self.log = []   # change log (independent replay in the self-check); never consumes rng

    # ---------------------------------------------------------------- helpers
    def adv_days(self, lo=0, hi=3):
        r = self.rng
        dd = r.randint(lo, hi)
        if dd == 0:
            self.now += timedelta(minutes=r.randint(40, 240))
        else:
            self.now = datetime(self.now.year, self.now.month, self.now.day, r.randint(9, 18), r.choice([2, 5, 10, 15, 20, 25, 30, 40, 45, 50, 55])) + timedelta(days=dd)

    def money(self, x):
        return self.cur + inr(x, self.rng, self.numstyle)

    def payterms(self):
        if self.adv_stated:
            return self.rng.choice([f"{self.adv}% advance, balance {self.net}", f"{self.adv}% advance with PO, balance {self.net}",
                                    f"{self.adv}% advance against PO, bal {self.net}"])
        return self.rng.choice([self.net, f"{self.net} from date of invoice", f"{self.net}, no advance"]) if self.net != "Due on receipt" else "Payment due on receipt of goods"

    def greet(self, to):
        first = to.split()[0]
        lastn = to.split()[-1]
        if self.formal:
            return self.rng.choice([f"Dear {first},", f"Dear Mr./Ms. {lastn},", f"Dear {first} ji,", f"Hello {first},"])
        return self.rng.choice([f"Dear {first},", f"Hi {first},", f"{first} ji,", f"Dear {first} ji,", f"{first},"])

    def sign(self, who, full=True):
        r = self.rng
        if who == "b":
            name, co, ph = self.buyer, self.bco, self.bphone
        else:
            name, co, ph = self.sup, self.sco, self.sphone
        close = r.choice(["Warm regards,", "Best regards,", "Regards,"]) if self.formal else r.choice(["Rgds,", "Regards,", "Thx & Rgds,", "Thanks,", "Rgds"])
        if not full:
            return f"{close}\n{name.split()[0] if r.random() < 0.6 else name}"
        s = f"{close}\n{name}\n{co}"
        if ph:
            s += f"\n{ph}"
        return s

    def add(self, who, subject, body, full_sig=None):
        if full_sig is None:
            full_sig = self.rng.random() < 0.55
        frm = (self.buyer, self.bmail) if who == "b" else (self.sup, self.smail)
        to = (self.sup, self.smail) if who == "b" else (self.buyer, self.bmail)
        text = f"{self.greet(to[0])}\n\n{body.strip()}\n\n{self.sign(who, full_sig)}"
        self.emails.append(dict(frm=frm, to=to, dt=self.now, subject=subject, body=text, who=who, core=body.strip(), full_sig=full_sig))

    def live(self):
        return [it for it in self.items if not it["cancelled"]]

    def line(self, i, it, mode):
        q, u, d = it["qty"], it["unit"], it["desc"]
        p = self.money(it["price"])
        if mode == "rfq":
            return f"{i}. {d} - {q} {u}"
        return self.rng.choice([f"{i}. {d} - {q} {u} @ {p} per {u}", f"{i}. {d} - {p} per {u} - qty {q}",
                                f"{i}. {d}: {q} {u} x {p}"]) if mode == "any" else f"{i}. {d} - {q} {u} @ {p}"

    def item_block(self, mode="any", items=None):
        items = self.live() if items is None else items
        m = self.rng.choice(["a", "b", "c"]) if mode == "any" else mode
        out = []
        for i, it in enumerate(items, 1):
            q, u, d, p = it["qty"], it["unit"], it["desc"], self.money(it["price"])
            if m == "rfq":
                out.append(f"{i}. {d} - {q} {u}")
            elif m == "a":
                out.append(f"{i}. {d} - {q} {u} @ {p} per {u}")
            elif m == "b":
                out.append(f"{i}. {d} - {p} per {u} - qty {q}")
            else:
                out.append(f"{i}. {d} - {q} {u} @ {p}")
        return "\n".join(out)

    def subj(self):
        return self.base_subj

    # ---------------------------------------------------------------- events
    def ev_rfq(self):
        r = self.rng
        self.base_subj = r.choice([f"RFQ - Misc items for {self.city} site", "Request for Quotation - Mixed Supplies",
                                   f"Enquiry - items reqd at {self.city}", f"RFQ for {self.city} - urgent", "Requirement of material"])
        intro = r.choice([f"Pls send your best quote for below items, delivery {self.city}:",
                          f"Pls send your best quote for the below items, delivery at {self.city}:",
                          f"We would be grateful if you could share your best quotation for the following items, for delivery in {self.city}:",
                          f"Need rates for below, delivery to our {self.city} site:"])
        tail = r.choice(["Pls revert asap with unit rates and payment terms.", "Pls also mention payment terms. Need it asap.",
                         "Kindly also confirm your payment terms and the earliest possible delivery date.",
                         "Pls share best rates and earliest delivery date asap."])
        greet = f"Greetings from {self.bco}.\n\n" if self.formal and r.random() < 0.5 else ""
        self.add("b", self.base_subj, f"{greet}{intro}\n\n{self.item_block('rfq')}\n\n{tail}", full_sig=True)
        self.events.append("rfq")

    def ev_quote(self):
        r = self.rng
        self.adv_days(0, 3)
        qtxt = f"PFA our quote no. {self.qt}." if self.qt else "Pls find our rates below."
        if self.qt and r.random() < 0.5:
            qtxt = f"Please find below our Quotation No. {self.qt}:"
        pay = f"Payment terms: {self.payterms()}." if r.random() < 0.85 or self.adv_stated else ""
        deliv = r.choice([f"Delivery: {self.city}, to be confirmed upon receipt of your PO.", f"Delivery: {self.city}.", ""])
        body = f"{r.choice(['Thx for the enquiry.', 'Thank you for your enquiry.', 'Thanks for the enquiry.'])} {qtxt}\n\n{self.item_block('any')}\n\n{pay}\n{deliv}"
        subj = f"RE: {self.base_subj}" + (f" - Quote {self.qt}" if self.qt and r.random() < 0.6 else "")
        self.add("s", subj, body, full_sig=True)
        if self.qt:
            self.base_subj = r.choice([f"Quote {self.qt}", f"Quotation {self.qt}", self.base_subj])
        self.events.append("quote")

    def ev_ask_date(self):
        r = self.rng
        self.adv_days(0, 2)
        self.add("b", f"RE: {self.base_subj} - delivery date",
                 f"Rates ok. Pls confirm earliest delivery date to {self.city}. Will release PO once confirmed.", full_sig=False)
        self.adv_days(0, 2)
        self.deliv = self.now.date() + timedelta(days=r.randint(10, 45))
        self.log.append(dict(k="deliv", v=self.deliv, post=self.po is not None))
        self.add("s", f"RE: {self.base_subj} - delivery date",
                 f"We can deliver all items to {self.city} by {self.fd(self.deliv)}. Payment {self.payterms()} as per quote.\n\nPls send PO.", full_sig=False)

    def ev_negotiate(self, rounds=None):
        """price negotiation before PO, 1-2 items, optional decline / counter."""
        r = self.rng
        live = self.live()
        k = min(len(live), r.choice([1, 1, 2, 2, 3]))
        tgt = r.sample(live, k)
        self.adv_days(1, 3)
        asks = []
        for it in tgt:
            asks.append(f"- {it['desc']} - {self.money(it['price'])} is on the higher side")
        decoy = None
        others = [it for it in live if it not in tgt]
        if others and r.random() < 0.4:
            decoy = r.choice(others)
            asks.append(f"- {decoy['desc']} - can you do something on this also?")
        acc = r.choice(["Rest of the rates are acceptable.", "Other rates are fine.", "Pricing for the rest is acceptable to us."])
        self.add("b", f"RE: {self.base_subj} - rates", f"{acc} However pls revise below before we release order:\n\n" + "\n".join(asks), full_sig=False)
        self.adv_days(1, 3)
        lines = []
        for it in tgt:
            disc = r.uniform(0.02, 0.12)
            newp = round(it["price"] * (1 - disc), 2) if it["price"] >= 100 else round(it["price"] * (1 - disc), 2)
            if newp >= it["price"]:
                newp = round(it["price"] - 0.5, 2)
            it["counter_first"] = newp
            it["price"] = newp
            self.log.append(dict(k="price", d=it["desc"], v=newp, post=self.po is not None))
            lines.append(f"{it['desc']} - revised to {self.money(newp)} per {it['unit']}")
        if decoy:
            lines.append(f"{decoy['desc']} - sorry, rate is already at our lowest, no change possible")
        self.add("s", f"RE: {self.base_subj} - rates",
                 "Considering the overall order, we can offer below:\n\n" + "\n".join(lines) + "\n\nAll other rates and terms remain unchanged.", full_sig=False)
        # second round on one item
        if r.random() < 0.45:
            it = r.choice(tgt)
            self.adv_days(0, 2)
            want = round(it["price"] * (1 - r.uniform(0.04, 0.1)), 2)
            self.add("b", f"RE: {self.base_subj} - rates",
                     f"Thx. For {it['desc']} our budget is {self.money(want)}. Pls meet us there and we will close today.", full_sig=False)
            self.adv_days(0, 1)
            if r.random() < 0.5:
                it["price"] = want
                self.log.append(dict(k="price", d=it["desc"], v=want, post=self.po is not None))
                self.add("s", f"RE: {self.base_subj} - rates", f"Ok, agreed at {self.money(want)} per {it['unit']} for {it['desc']}. Pls release PO.", full_sig=False)
            else:
                mid = round((want + it["price"]) / 2, 2)
                it["price"] = mid
                self.log.append(dict(k="price", d=it["desc"], v=mid, post=self.po is not None))
                self.add("s", f"RE: {self.base_subj} - rates",
                         f"{self.money(want)} not possible. Best we can do is {self.money(mid)} per {it['unit']} for {it['desc']}, final.", full_sig=False)
                self.adv_days(0, 1)
                self.add("b", f"RE: {self.base_subj} - rates", f"Ok, {self.money(mid)} accepted. PO to follow.", full_sig=False)
        self.events.append("negotiate")

    def ev_po(self, reissue=False, changes_txt=""):
        r = self.rng
        self.adv_days(0, 3)
        if self.deliv is None:
            self.deliv = self.now.date() + timedelta(days=r.randint(10, 45))
            self.log.append(dict(k="deliv", v=self.deliv, post=False))
        new = f"PO/{self.now.year}/{r.randint(100, 9999)}"
        while new == self.po:
            new = f"PO/{self.now.year}/{r.randint(100, 9999)}"
        dated = self.fd(self.now.date())
        against = f" against your quote {self.qt}" if self.qt else ""
        if reissue:
            old = self.po
            self.po_cancelled = old
            subj = r.choice([f"{new} - replaces cancelled {old}", f"{old} cancelled - replaced by {new}"])
            body = (f"{old} stands cancelled. PFA {new} dated {dated} which replaces it.\n\nItems:\n{self.item_block('c')}\n\n"
                    f"Delivery {self.city} on {self.fd(self.deliv)}. {self.payterms()}.")
        else:
            subj = r.choice([f"{new} against {self.qt}" if self.qt else f"Purchase Order {new}", f"Purchase Order {new} - {self.bco}"])
            if r.random() < 0.5:
                body = f"PFA PO no. {new} dated {dated}{against}.\n\nItems, qty and rates as per {'quote' if not any(it['price'] != it['qp'] for it in self.items) else 'agreed rates'}. Delivery {self.city} by {self.fd(self.deliv)}. Payment {self.payterms()}.\n\nPls acknowledge."
            else:
                body = f"Please find below our Purchase Order {new} dated {dated}{against}:\n\n{self.item_block('any')}\n\nDelivery at {self.city} on {self.fd(self.deliv)}.\nPayment: {self.payterms()}.\n\nPls confirm receipt."
            self.po_date = self.now.date()
        self.po = new
        self.log.append(dict(k="po", v=new, date=None if reissue else self.now.date(), reissue=reissue))
        self.add("b", subj, body, full_sig=True)
        self.emails[-1]["kind"] = "po"
        self.base_subj = subj
        self.adv_days(0, 2)
        extra = f" Have closed {self.po_cancelled} in our system." if reissue else ""
        adv = f" Pls arrange {self.adv}% advance." if self.adv_stated and r.random() < 0.6 else ""
        self.add("s", f"RE: {subj}", f"Recd {new}, thx. Order confirmed.{extra} Will dispatch to meet {self.city} delivery on {self.fd(self.deliv)}.{adv}", full_sig=False)
        self.events.append("reissue" if reissue else "po")

    def _amend_ops(self, n_ops):
        """returns list of (text_request, text_confirm) and mutates items."""
        r = self.rng
        reqs, confs = [], []
        ops = []
        for _ in range(n_ops):
            live = [it for it in self.live() if not it.get("_touched")]
            if len(live) < 2:
                break
            op = r.choice(["cancel", "qty", "qty", "price"])
            it = r.choice(live)
            it["_touched"] = True
            if op == "cancel" and len(self.live()) > 2:
                it["cval"] = round(it["qty"] * it["price"], 2)
                it["cancelled"] = True
                self.log.append(dict(k="cancel", d=it["desc"], post=self.po is not None))
                reqs.append(f"{it['desc']} - pls cancel this item, no longer reqd.")
                confs.append(f"{it['desc']} cancelled.")
            elif op == "price":
                newp = round(it["price"] * (1 - r.uniform(0.03, 0.1)), 2)
                reqs.append(f"{it['desc']} - {self.money(it['price'])} is on the higher side. Pls revise.")
                confs.append(f"For {it['desc']} we can do {self.money(newp)} per {it['unit']}, qty {it['qty']} {it['unit']} unchanged.")
                it["price"] = newp
                self.log.append(dict(k="price", d=it["desc"], v=newp, post=self.po is not None))
            else:
                old = it["qty"]
                new = max(1, old + r.choice([-1, 1]) * max(1, int(old * r.choice([0.2, 0.25, 0.4, 0.5, 1.0]))))
                if new == old:
                    new = old + 1
                it["qty"] = new
                self.log.append(dict(k="qty", d=it["desc"], v=new, post=self.po is not None))
                reqs.append(f"{it['desc']} - pls change qty from {old} {it['unit']} to {new} {it['unit']}.")
                confs.append(f"{it['desc']} qty revised to {new} {it['unit']}, rate same.")
            ops.append(op)
        for it in self.items:
            it.pop("_touched", None)
        return reqs, confs, ops

    def ev_amend(self):
        r = self.rng
        self.adv_days(2, 8)
        reqs, confs, _ = self._amend_ops(r.choice([1, 1, 2]))
        if not reqs:
            return
        subj = r.choice([f"{self.po} - changes", f"Changes to order - {self.po}", f"{self.po} - amendment"])
        intro = "Pls note below changes to the order:" if len(reqs) > 1 else "Pls note below change:"
        self.add("b", subj, f"{intro}\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(reqs, 1)) +
                 "\n\nAll other items, qty, rates and delivery date remain same. Pls confirm asap.", full_sig=False)
        self.adv_days(0, 2)
        bal = f"\n\nBalance items to be supplied:\n{self.item_block('c')}" if r.random() < 0.6 else ""
        self.add("s", f"RE: {subj}", "Noted. " + " ".join(confs) + bal + f"\n\nDelivery {self.city} by {self.fd(self.deliv)}, no other change.", full_sig=False)
        self.base_subj = subj
        self.events.append("amend")

    def ev_change_reissue(self):
        r = self.rng
        self.adv_days(2, 6)
        reqs, confs, _ = self._amend_ops(r.choice([1, 2, 2]))
        subj = f"RE: {self.po} - changes reqd"
        self.add("b", subj, f"{r.choice(['Two points', 'Few points', 'Some changes'])} before we release advance:\n\n" +
                 "\n".join(f"{i}. {t}" for i, t in enumerate(reqs, 1)) + f"\n\nWe will need to cancel {self.po} and reissue once agreed.", full_sig=False)
        self.adv_days(0, 2)
        self.add("s", subj, "Noted. " + " ".join(confs) + f" All other rates as per {self.qt or 'our offer'}.\n\nPls send revised PO.", full_sig=False)
        self.ev_po(reissue=True)

    def ev_reschedule(self):
        r = self.rng
        self.adv_days(3, 10)
        if self.deliv_initial is None:
            self.deliv_initial = self.deliv
        old = self.deliv
        prop = old + timedelta(days=r.randint(5, 18))
        reason = r.choice(["Due to delay at our end on raw material", "Due to transporter strike", "Due to stock arrival delay",
                           "Due to festival holidays at the factory", "Due to the qty change and stock position"])
        subj = f"{self.po} - delivery date revision"
        self.add("s", subj, f"{reason}, we will not make {self.fd(old)}. Request to revise delivery at {self.city} to {self.fd(prop)}. Pls confirm.\n\nSorry for the inconvenience.", full_sig=False)
        self.adv_days(0, 2)
        if r.random() < 0.35:
            # buyer rejects, settle in between
            self.add("b", f"RE: {subj}", f"{self.fd(prop)} is too late for us, site work starts before that. Pls try to advance.", full_sig=False)
            self.adv_days(0, 1)
            mid = old + timedelta(days=max(2, (prop - old).days // 2))
            self.add("s", f"RE: {subj}", f"We have re-planned. Can deliver at {self.city} on {self.fd(mid)}, that is the best possible.", full_sig=False)
            prop = mid
            self.adv_days(0, 1)
        self.deliv = prop
        self.log.append(dict(k="deliv", v=prop, post=self.po is not None))
        self.add("b", f"RE: {subj}", f"Ok, accepted. Revised delivery at {self.city} {self.fd(prop)} under {self.po}. No further slippage pls.", full_sig=False)
        self.events.append("reschedule")

    def ev_decline_ask(self):
        """buyer asks for discount after PO; supplier declines -> no change (decoy)."""
        r = self.rng
        it = r.choice(self.live())
        self.adv_days(1, 4)
        self.add("b", f"RE: {self.base_subj}", f"One request - can you give some discount on {it['desc']}? Competitor is quoting lower.", full_sig=False)
        self.adv_days(0, 2)
        self.add("s", f"RE: {self.base_subj}", f"Sorry, {self.money(it['price'])} per {it['unit']} is already our best price for {it['desc']}. Rates remain as per PO.", full_sig=False)
        self.events.append("decline")

    def ev_close(self):
        r = self.rng
        self.adv_days(0, 2)
        self.add("b", f"RE: {self.base_subj}", r.choice(["Confirmed, thx. Pls share dispatch details once goods are sent.",
                                                        "Ok noted. Pls send proforma for advance.", "Thanks. Pls ensure timely dispatch."]), full_sig=False)

    # ---------------------------------------------------------------- build
    def build(self):
        r, st = self.rng, self.style
        if st in V3_STYLES:
            return self.build_v3()
        self.ev_rfq()
        self.ev_quote()
        if st == "forwarded":
            st = r.choice(["rfq_amend", "po_reissue", "renegotiate", "reschedule"])
            self.inner = st
        if st == "renegotiate" or r.random() < 0.25:
            self.ev_negotiate()
        if r.random() < 0.35:
            self.ev_ask_date()
        self.ev_po()
        if st == "rfq_amend":
            self.ev_amend()
            if r.random() < 0.3:
                self.ev_amend()
        elif st == "po_reissue":
            self.ev_change_reissue()
        elif st == "reschedule":
            self.ev_reschedule()
        if r.random() < 0.3 and st != "rfq_amend":
            self.ev_amend()
        if r.random() < 0.25 and "reschedule" not in self.events:
            self.ev_reschedule()
        if r.random() < 0.2:
            self.ev_decline_ask()
        if r.random() < 0.5 or len(self.emails) < 4:
            self.ev_close()
        # unique most-expensive
        live = self.live()
        mx = max(it["price"] for it in live)
        if sum(1 for it in live if it["price"] == mx) > 1:
            return False
        return 4 <= len(self.emails) <= 12

    # ---------------------------------------------------------------- render
    def render(self):
        r = self.rng
        if self.style == "forwarded":
            return self.render_forwarded()
        if self.style in V3_RENDER:
            return getattr(self, V3_RENDER[self.style])()
        parts = []
        prev = None
        for e in self.emails:
            hdr = f"From: {e['frm'][0]} <{e['frm'][1]}>\nTo: {e['to'][0]} <{e['to'][1]}>\n"
            if r.random() < 0.1:
                hdr += f"Cc: {person(r)} <purchase@{e['frm'][1].split('@')[1]}>\n"
            hdr += f"Date: {self.fh(e['dt'])}\nSubject: {e['subject']}\n\n"
            txt = hdr + e["body"]
            if prev is not None and r.random() < self.quote_prob:
                ql = prev["body"].splitlines()[:r.randint(4, 12)]
                txt += "\n\n" + "\n".join(("> " + l) if l else ">" for l in ql)
            parts.append(txt)
            prev = e
        return self.sep.join(parts)

    def render_forwarded(self):
        r = self.rng
        colleague = person(r)
        cmail = email_of(colleague, self.bco, r)
        fwd_dt = self.emails[-1]["dt"] + timedelta(hours=r.randint(1, 30))
        top = (f"From: {self.buyer} <{self.bmail}>\nTo: {colleague} <{cmail}>\nDate: {self.fh(fwd_dt)}\n"
               f"Subject: FW: {self.emails[-1]['subject']}\n\n{colleague.split()[0]},\n\n"
               f"{r.choice(['Fwd full trail for your records. Pls book in ERP and arrange payment as per terms.', 'Pls see below trail with the supplier and update the PO register accordingly.', 'FYI - complete mail chain below. Final position is as per the last mails.'])}\n\n"
               f"{self.buyer.split()[0]}\n")
        mode = r.choice(["outlook", "gmail"])
        chunks = [top]
        for e in reversed(self.emails):
            if mode == "outlook":
                chunks.append(f"-----Original Message-----\nFrom: {e['frm'][0]} <{e['frm'][1]}>\nSent: {self.fh(e['dt'])}\nTo: {e['to'][0]}\nSubject: {e['subject']}\n\n{e['body']}\n")
            else:
                chunks.append(f"---------- Forwarded message ---------\nOn {self.fh(e['dt'])}, {e['frm'][0]} <{e['frm'][1]}> wrote:\nSubject: {e['subject']}\n\n{e['body']}\n")
        return "\n".join(chunks)


# ======================================================================================================= v3 train styles
# multiparty    3-5 people (procurement head, accounts, stores/logistics, supplier dispatch) chime in; only some mails
#               carry the authoritative change, the others are chatter or a declined suggestion
# inline_reply  supplier answers a change request inline ("see my comments below in red"), interleaved with quotes
# hinglish      informal mails + a WhatsApp chat pasted into a mail ("bhai qty 20 kar do") that carries the amendment
# html_export   HTML-to-text export artefacts: [cid:image001.png], CAUTION banners, <mailto:> residue, &nbsp;, disclaimers
# partial_quote every reply quotes the previous mail, cut off mid-way ("...", "[Quoted text hidden]")
# attach_table  the PO and the revised PO arrive as an attachment summary table pasted as text
V3_STYLES = ["multiparty", "inline_reply", "hinglish", "html_export", "partial_quote", "attach_table"]
V3_RENDER = {"html_export": "render_html", "partial_quote": "render_partial", "multiparty": "render_multi"}
DISCLAIMERS = [
    "DISCLAIMER: This e-mail and any files transmitted with it are confidential and intended solely for the use of the "
    "individual or entity to whom they are addressed. If you have received this e-mail in error please notify the sender "
    "immediately and delete it from your system. Any views or opinions presented in this e-mail are solely those of the "
    "author and do not necessarily represent those of {co}. The company accepts no liability for any damage caused by any "
    "virus transmitted by this e-mail.",
    "The information contained in this electronic message and any attachments to this message are intended for the "
    "exclusive use of the addressee(s) and may contain proprietary, confidential or privileged information. If you are not "
    "the intended recipient, you should not disseminate, distribute or copy this e-mail. Please notify the sender "
    "immediately and destroy all copies of this message and any attachments. WARNING: Computer viruses can be transmitted "
    "via email. The recipient should check this email and any attachments for the presence of viruses. {co} accepts no "
    "liability for any damage caused by any virus transmitted by this email.",
    "Confidentiality Notice: This communication is intended only for the person or entity to which it is addressed and may "
    "contain confidential and/or privileged material. Any review, retransmission, dissemination or other use of, or taking "
    "of any action in reliance upon, this information by persons or entities other than the intended recipient is "
    "prohibited. Please consider the environment before printing this e-mail. {co} | Registered Office: {city}.",
]
CAUTIONS = ["CAUTION: External email. Do not click links or open attachments unless you recognize the sender and know the content is safe.",
            "[EXTERNAL] This email originated from outside of the organization. Do not click links or open attachments unless you recognize the sender.",
            "*** CAUTION: This email originated from outside of {co}. Be careful with links and attachments. ***",
            "External Sender - Use caution when opening attachments or clicking links."]


def _initials(name):
    return "".join(w[0] for w in name.split()).upper()


def _uniq_person(rng, used):
    while True:
        p = person(rng)
        if p.split()[0] not in {u.split()[0] for u in used}:
            used.add(p)
            return p


def build_v3(self):
    r, st = self.rng, self.style
    if st == "hinglish":
        self.formal = False
    if st == "inline_reply":
        self.quote_prob = 0.0
    self.ev_rfq()
    self.ev_quote()
    if r.random() < 0.4:
        self.ev_negotiate()
    if r.random() < 0.3:
        self.ev_ask_date()
    self.ev_po()
    if st == "attach_table":
        po_mail = [e for e in self.emails if e.get("kind") == "po"][-1]
        po_mail["body"] += "\n\n" + self.table_block(f"{self.po.replace('/', '_')}.pdf", "Purchase Order")
    mode = {"inline_reply": "inline", "hinglish": "whatsapp", "attach_table": "table"}.get(st, "plain")
    self.ev_amend3(mode)
    if r.random() < 0.4:
        self.ev_amend3(mode if r.random() < 0.6 else "plain")
    if r.random() < 0.35:
        self.ev_reschedule()
    if r.random() < 0.2:
        self.ev_decline_ask()
    if r.random() < 0.5 or len(self.emails) < 4:
        self.ev_close()
    if st == "multiparty":
        self.add_parties()
    live = self.live()
    mx = max(it["price"] for it in live)
    if sum(1 for it in live if it["price"] == mx) > 1:
        return False
    return 4 <= len(self.emails) <= 16


def table_block(self, fname, title):
    r = self.rng
    rows = []
    anyc = any(it["cancelled"] for it in self.items)
    tot = 0.0
    for i, it in enumerate(self.items, 1):
        amt = 0.0 if it["cancelled"] else round(it["qty"] * it["price"], 2)
        tot += amt
        rows.append([str(i), it["desc"], str(it["qty"]), it["unit"], inr(it["price"], r, self.numstyle), inr(amt, r, self.numstyle)]
                    + (["Cancelled" if it["cancelled"] else "Active"] if anyc else []))
    head = ["S.No", "Description", "Qty", "Unit", "Rate (INR)", "Amount (INR)"] + (["Status"] if anyc else [])
    tot_row = ["", "Total", "", "", "", inr(round(tot, 2), r, self.numstyle)] + ([""] if anyc else [])
    fmt = r.choice(["pipe", "fixed", "tab"])
    if fmt == "pipe":
        lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
        lines += ["| " + " | ".join(x) + " |" for x in rows + [tot_row]]
    elif fmt == "tab":
        lines = ["\t".join(head)] + ["\t".join(x) for x in rows + [tot_row]]
    else:
        w = [max(len(x[j]) for x in [head] + rows + [tot_row]) for j in range(len(head))]
        lines = ["  ".join(x[j].ljust(w[j]) for j in range(len(head))).rstrip() for x in [head] + rows + [tot_row]]
        lines.insert(1, "-" * len(lines[0]))
    kb = r.randint(38, 420)
    top = r.choice([f"Attachment: {fname} ({kb} KB)\n--- attachment text (auto-extracted) ---",
                    f"[Attachment summary: {fname} - {title}]", f"<< {fname} >>  {title} - summary pasted below for quick reference:"])
    return top + "\n" + "\n".join(lines)


def ev_amend3(self, mode):
    """change request with per-line outcome (agree / decline / counter); GT = outcome applied to the state."""
    r = self.rng
    self.adv_days(2, 8)
    live = self.live()
    cands = r.sample(live, min(len(live), r.choice([1, 2, 2, 3])))
    n_live = len(live)
    reqs = []
    for it in cands:
        kind = r.choice(["qty", "qty", "price", "cancel"])
        if kind == "cancel" and n_live <= 2:
            kind = "qty"
        out = r.choices(["agree", "decline", "counter"], [0.6, 0.2, 0.2])[0]
        q = dict(kind=kind, it=it, out=out, old_q=it["qty"], old_p=it["price"])
        if kind == "cancel":
            if out == "counter":
                q["out"] = "agree"
            if q["out"] == "agree":
                n_live -= 1
        elif kind == "qty":
            old = it["qty"]
            ask = max(1, old + r.choice([-1, 1]) * max(1, int(old * r.choice([0.2, 0.25, 0.4, 0.5, 1.0]))))
            if ask == old:
                ask = old + 1
            q["ask"] = ask
            if out == "counter":
                c = old + (ask - old) // 2
                if c in (old, ask):
                    q["out"] = "agree"
                else:
                    q["counter"] = c
        else:
            q["ask"] = round(it["price"] * (1 - r.uniform(0.05, 0.12)), 2)
            if out == "counter":
                c = round((q["ask"] + it["price"]) / 2, 2)
                if c in (q["ask"], it["price"]):
                    q["out"] = "agree"
                else:
                    q["counter"] = c
        reqs.append(q)
    for q in reqs:
        it = q["it"]
        if q["out"] == "decline":
            continue
        if q["kind"] == "cancel":
            it["cval"] = round(it["qty"] * it["price"], 2)
            it["cancelled"] = True
            self.log.append(dict(k="cancel", d=it["desc"], post=True))
        else:
            v = q["counter"] if q["out"] == "counter" else q["ask"]
            it["qty" if q["kind"] == "qty" else "price"] = v
            self.log.append(dict(k=q["kind"], d=it["desc"], v=v, post=True))
    subj = r.choice([f"{self.po} - changes", f"Changes to order - {self.po}", f"{self.po} - amendment", f"RE: {self.po} - revision reqd"])
    M = self.money
    if mode == "whatsapp":
        return self._amend_whatsapp(reqs, subj)
    req_txt, ans_txt = [], []
    for q in reqs:
        it, u, d = q["it"], q["it"]["unit"], q["it"]["desc"]
        if q["kind"] == "qty":
            req_txt.append(f"{d} - pls change qty from {q['old_q']} {u} to {q['ask']} {u}.")
            ans_txt.append({"agree": f"Agreed, qty revised to {q['ask']} {u}.",
                            "decline": f"Sorry, {q['ask']} {u} is not possible from current stock. Qty remains {q['old_q']} {u}.",
                            "counter": (f"We can supply max {q.get('counter')} {u} against this, so qty revised to {q.get('counter')} {u}."
                                        if q["ask"] > q["old_q"] else
                                        f"Material for {q.get('counter')} {u} is already allocated, so we can reduce only to {q.get('counter')} {u}. Qty revised to {q.get('counter')} {u}.")}[q["out"]])
        elif q["kind"] == "price":
            req_txt.append(f"{d} - {M(q['old_p'])} is on the higher side. Pls revise to {M(q['ask'])} per {u}.")
            ans_txt.append({"agree": f"Ok, {M(q['ask'])} per {u} agreed.",
                            "decline": f"Sorry, {M(q['old_p'])} is already our lowest. No change in rate.",
                            "counter": f"{M(q['ask'])} is not possible. Best we can do is {M(q['counter']) if 'counter' in q else ''} per {u}."}[q["out"]])
        else:
            req_txt.append(f"{d} - pls cancel this item, no longer reqd.")
            ans_txt.append({"agree": "Ok, cancelled.",
                            "decline": "Sorry, material is already procured against your PO, so we cannot cancel. Will supply as per PO."}[q["out"]])
    intro = "Pls note below changes to the order:" if len(reqs) > 1 else "Pls note below change:"
    self.add("b", subj, f"{intro}\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(req_txt, 1)) +
             "\n\nAll other items, qty, rates and delivery date remain same. Pls confirm asap.", full_sig=False)
    self.emails[-1]["kind"] = "amend_req"
    self.adv_days(0, 2)
    if mode == "inline":
        tag = r.choice([f"[{_initials(self.sup)}]", f"<<{self.sup.split()[0]}>>", "-->", f"{self.sup.split()[0].upper()}:", "ANS:"])
        intro2 = r.choice(["Pls see my comments inline below.", "Pls see my comments below in red.", f"Replies inline below, marked {tag}",
                           "Answers below in blue against each point."])
        body = [intro2, "", f"> {intro}", ">"]
        for i, (a, b) in enumerate(zip(req_txt, ans_txt), 1):
            body += [f"> {i}. {a}", f"{tag} {b}", ">"]
        body += ["> All other items, qty, rates and delivery date remain same. Pls confirm asap.", f"{tag} Noted, no other change."]
        self.add("s", f"RE: {subj}", "\n".join(body), full_sig=False)
    else:
        body = "Noted. Pls see below:\n\n" + "\n".join(f"{i}. {q['it']['desc']}: {a}" for i, (q, a) in enumerate(zip(reqs, ans_txt), 1))
        body += f"\n\nDelivery {self.city} by {self.fd(self.deliv)}, no other change."
        self.add("s", f"RE: {subj}", body, full_sig=False)
    cnt = [q for q in reqs if q["out"] == "counter"]
    if cnt or mode == "table":
        self.adv_days(0, 1)
        acc = " ".join(f"{q['it']['desc']} at {q['counter']} {q['it']['unit']} is fine." if q["kind"] == "qty"
                       else f"{q['it']['desc']} at {M(q['counter'])} per {q['it']['unit']} accepted." for q in cnt)
        body = (("Ok. " + acc) if cnt else "Thx for confirming.")
        if mode == "table":
            body += " PFA revised order summary for your records.\n\n" + self.table_block(
                f"{self.po.replace('/', '_')}_Rev{sum(1 for e in self.emails if e.get('kind') == 'amend_req')}.xlsx", "Revised order summary")
        self.add("b", f"RE: {subj}", body, full_sig=False)
    self.base_subj = subj
    self.events.append("amend")


HING_FILL = ["haan bolo", "call kar raha hu, utha nahi rahe", "meeting me hu, 10 min me baat karta hu", "<Media omitted>", "ok",
             "pakka?", "haan pakka", "ji", "PO revised karke bhej dena", "dispatch kab tak hoga?", "is week ke andar", "theek hai"]


def _amend_whatsapp(self, reqs, subj):
    r, M = self.rng, self.money
    bn, sn = self.buyer, self.sup
    if r.random() < 0.5:
        bn, sn = bn.split()[0], sn.split()[0] + " " + self.sco.split()[0]
    msgs = []
    if r.random() < 0.6:
        msgs.append((bn, r.choice(["bhai ek do changes hai order me", "namaste ji, order me thoda change hai", "hello bhai, PO me change karna hai"])))
        msgs.append((sn, r.choice(["haan bolo", "ji bataiye", "haan ji bolo"])))
    for q in reqs:
        it, u, d = q["it"], q["it"]["unit"], q["it"]["desc"]
        if q["kind"] == "qty":
            msgs.append((bn, r.choice([f"bhai {d} ki qty {q['old_q']} se {q['ask']} kar do", f"{d} - {q['ask']} {u} kar do, {q['old_q']} nahi chahiye",
                                       f"ek change hai, {d} {q['ask']} {u} chahiye, {q['old_q']} nahi"])))
            if q["out"] == "agree":
                msgs.append((sn, r.choice([f"ok ho jayega, {q['ask']} {u} kar diya", f"done bhai, {d} {q['ask']} {u}", f"theek hai ji, {q['ask']} {u} final"])))
            elif q["out"] == "decline":
                msgs.append((sn, f"bhai {q['ask']} possible nahi hai, stock nahi hai. {q['old_q']} {u} hi rahega"))
                msgs.append((bn, f"chalo theek hai, {q['old_q']} hi bhejo"))
            else:
                msgs.append((sn, f"{q['ask']} nahi ho payega, max {q['counter']} {u} de sakte hai" if q["ask"] > q["old_q"]
                             else f"{q['ask']} tak kam nahi hoga, {q['counter']} {u} ka material allocate ho chuka hai, {q['counter']} lena padega"))
                msgs.append((bn, f"ok {q['counter']} hi bhej do"))
        elif q["kind"] == "price":
            msgs.append((bn, f"{d} ka rate {M(q['old_p'])} zyada hai yaar, {M(q['ask'])} karo"))
            if q["out"] == "agree":
                msgs.append((sn, f"ok {M(q['ask'])} kar dete hai, aapke liye special"))
            elif q["out"] == "decline":
                msgs.append((sn, f"bhai rate already lowest hai, {M(q['old_p'])} hi rahega"))
                msgs.append((bn, "ok theek hai"))
            else:
                msgs.append((sn, f"{M(q['ask'])} nahi hoga, {M(q['counter'])} final kar do"))
                msgs.append((bn, f"done, {M(q['counter'])} chalega"))
        else:
            msgs.append((bn, f"{d} cancel kar do, abhi zarurat nahi hai"))
            if q["out"] == "agree":
                msgs.append((sn, r.choice(["ok cancel kar diya", f"done, {d} cancel"])))
            else:
                msgs.append((sn, f"bhai {d} ka material aa chuka hai, cancel nahi ho payega"))
                msgs.append((bn, "achha theek hai, bhej do"))
        if r.random() < 0.3:
            msgs.append((r.choice([bn, sn]), r.choice(HING_FILL)))
    msgs.append((bn, r.choice(["baaki sab same rahega", "baaki sab as per PO", "baki koi change nahi"])))
    msgs.append((sn, r.choice(["ok ji 👍", "done", "theek hai, noted"])))
    day = self.now.date() - timedelta(days=r.choice([0, 0, 1]))
    t = datetime(day.year, day.month, day.day, r.randint(8, 12), r.randint(0, 59))
    fmt = r.choice(["ios", "android"])
    lines = []
    for who, m in msgs:
        t += timedelta(minutes=r.randint(1, 25))
        if fmt == "ios":
            h12 = t.hour % 12 or 12
            lines.append(f"[{t.day:02d}/{t.month:02d}/{t.year % 100:02d}, {h12}:{t.minute:02d}:{t.second:02d} {'PM' if t.hour >= 12 else 'AM'}] {who}: {m}")
        else:
            lines.append(f"{t.day:02d}/{t.month:02d}/{t.year}, {t.hour:02d}:{t.minute:02d} - {who}: {m}")
    if self.now < t:
        self.now = t + timedelta(minutes=r.randint(20, 90))
    intro = r.choice([f"As discussed on WhatsApp, pasting our chat below for record. Pls treat this as the amendment to {self.po} and send revised confirmation.",
                      f"bhai whatsapp chat neeche paste kar raha hu for record. {self.po} isi hisaab se update kar dena.",
                      f"Copying our WhatsApp conversation below so that it is on mail. {self.po} to be amended accordingly."])
    self.add("b", subj, intro + "\n\n" + "\n".join(lines), full_sig=False)
    self.emails[-1]["kind"] = "amend_req"
    self.adv_days(0, 2)
    self.add("s", f"RE: {subj}", r.choice(["Noted ji, will update in system.", f"Received. {self.po} updated as per chat, revised confirmation to follow.",
                                           "ok ji, noted. Revised PI bhej denge."]), full_sig=False)
    self.base_subj = subj
    self.events.append("amend")


def add_parties(self):
    r = self.rng
    used = {self.buyer, self.sup}
    bdom, sdom = self.bmail.split("@")[1], self.smail.split("@")[1]
    head = _uniq_person(r, used)
    acc = _uniq_person(r, used)
    sto = _uniq_person(r, used)
    s2 = _uniq_person(r, used)
    P = {"head": (head, f"{head.split()[0].lower()}.{head.split()[-1].lower().replace(chr(39), '')}@{bdom}", r.choice(["Head - Procurement", "GM Purchase", "Procurement Manager"]), "b"),
         "acc": (acc, r.choice(["accounts@", "ap@", "finance@"]) + bdom, r.choice(["Accounts", "Finance & Accounts", "Accounts Payable"]), "b"),
         "sto": (sto, r.choice(["stores@", "logistics@", "site.stores@"]) + bdom, r.choice(["Stores", "Logistics", "Site Stores"]), "b"),
         "s2": (s2, r.choice(["dispatch@", "sales.coord@", "orders@"]) + sdom, r.choice(["Dispatch", "Sales Coordinator", "Order Desk"]), "s")}
    active = ["head", "acc", "sto", "s2"]
    r.shuffle(active)
    active = active[:r.choice([1, 2, 2, 3])]
    if "sto" not in active and r.random() < 0.6:
        active.append("sto")
    self.parties = {k: P[k] for k in active}

    def psign(k):
        nm, _, title, side = P[k]
        return f"{r.choice(['Regards,', 'Rgds,', 'Thanks,'])}\n{nm}\n{title}\n{self.bco if side == 'b' else self.sco}"

    def mk(k, to, subject, core, dt):
        nm, ml, _, side = P[k]
        return dict(frm=(nm, ml), to=to, dt=dt, subject=subject, body=f"{self.greet(to[0])}\n\n{core}\n\n{psign(k)}",
                    who=side, core=core, full_sig=True, party=k)
    # authoritative change mails sent by the procurement head instead of the buyer
    if "head" in active:
        for e in self.emails:
            if e.get("kind") == "amend_req" and r.random() < 0.7:
                e["frm"] = P["head"][:2]
                extra = r.choice(["", f"(Sending on behalf of {self.buyer.split()[0]}, who is travelling.)\n\n"])
                e["core"] = extra + e["core"]
                e["body"] = f"{self.greet(e['to'][0])}\n\n{e['core']}\n\n{psign('head')}"
                e["party"] = "head"
    po_i = next(i for i, e in enumerate(self.emails) if e.get("kind") == "po")
    ins = []
    if "acc" in active and po_i + 2 < len(self.emails):
        a, b = self.emails[po_i + 1]["dt"], self.emails[po_i + 2]["dt"]
        core = (f"Pls send proforma invoice for the {self.adv}% advance against {self.po}. Payment will be processed within 2 working days."
                if self.adv_stated else f"Pls ensure your invoice quotes {self.po} and our GSTIN, otherwise payment will be held.")
        ins.append((po_i + 2, mk("acc", (self.sup, self.smail), f"RE: {self.emails[po_i]['subject']}", core, a + (b - a) / 2)))
    for pos, e in sorted(ins, key=lambda x: -x[0]):
        self.emails.insert(pos, e)
    tail = []
    if "sto" in active:
        it = r.choice(self.live())
        q2 = it["qty"] + max(1, it["qty"] // r.choice([2, 4, 5]))
        self.adv_days(0, 2)
        tail.append(mk("sto", (self.buyer, self.bmail), f"RE: {self.base_subj}",
                       r.choice([f"Site is asking if we can take {q2} {it['unit']} of {it['desc']} instead of {it['qty']}. {self.buyer.split()[0]}, pls check with supplier.",
                                 f"{self.buyer.split()[0]}, can we increase {it['desc']} to {q2} {it['unit']}? Site engineer says {it['qty']} will be short."])
                       + " Also unloading only between 10 am and 5 pm, pls ask them to share vehicle details one day before.", self.now))
        self.adv_days(0, 1)
        who = r.choice(["buyer", "head"]) if "head" in active else "buyer"
        core = r.choice([f"No, {it['desc']} stays at {it['qty']} {it['unit']} as per the order. Not approved, no change to {self.po}.",
                         f"Not approved. Pls go with {it['qty']} {it['unit']} of {it['desc']} as ordered, we will not amend {self.po} for this."])
        if who == "buyer":
            tail.append(dict(frm=(self.buyer, self.bmail), to=(P["sto"][0], P["sto"][1]), dt=self.now, subject=f"RE: {self.base_subj}",
                             body=f"{self.greet(P['sto'][0])}\n\n{core}\n\n{self.sign('b', False)}", who="b", core=core, full_sig=False))
        else:
            tail.append(mk("head", (P["sto"][0], P["sto"][1]), f"RE: {self.base_subj}", core, self.now))
    if "s2" in active:
        self.adv_days(0, 2)
        tail.append(mk("s2", (self.buyer, self.bmail), f"RE: {self.base_subj}",
                       r.choice([f"Dispatch against {self.po} is planned to reach {self.city} on {self.fd(self.deliv)}. LR copy will be shared once the vehicle leaves.",
                                 f"This is to update that material for {self.po} is under packing. Delivery at {self.city} on {self.fd(self.deliv)} as agreed."]), self.now))
    self.emails += tail


def render_multi(self):
    r = self.rng
    pool = [(v[0], v[1]) for v in getattr(self, "parties", {}).values()]
    parts = []
    for e in self.emails:
        hdr = f"From: {e['frm'][0]} <{e['frm'][1]}>\nTo: {e['to'][0]} <{e['to'][1]}>\n"
        cc = [p for p in pool if p[0] not in (e["frm"][0], e["to"][0])]
        if e.get("party") or (e["dt"].date() >= (self.po_date or e["dt"].date()) and r.random() < 0.6):
            cc = cc[:r.randint(1, len(cc))] if cc else []
            if cc:
                hdr += "Cc: " + "; ".join(f"{n} <{m}>" for n, m in cc) + "\n"
        hdr += f"Date: {self.fh(e['dt'])}\nSubject: {e['subject']}\n\n"
        parts.append(hdr + e["body"])
    return self.sep.join(parts)


def render_html(self):
    r = self.rng
    cid = f"{r.randint(0, 0xFFFFFFFF):08X}.{r.randint(0, 0xFFFFFFFF):08X}"
    disc_b, disc_s = r.choice(DISCLAIMERS), r.choice(DISCLAIMERS)
    caution = r.choice(CAUTIONS)
    mailto = r.random() < 0.6
    nbsp = r.random() < 0.6
    parts = []
    for k, e in enumerate(self.emails):
        fm = f"{e['frm'][1]}<mailto:{e['frm'][1]}>" if mailto else e["frm"][1]
        tm = f"{e['to'][1]}<mailto:{e['to'][1]}>" if mailto else e["to"][1]
        hdr = f"From: {e['frm'][0]} <{fm}>\nSent: {self.fh(e['dt'])}\nTo: {e['to'][0]} <{tm}>\nSubject: {e['subject']}\n\n"
        if e["who"] == "s" and r.random() < 0.85:
            hdr += caution.format(co=self.bco) + "\n\n"
        body = e["body"]
        if nbsp:
            body = body.replace("\n\n", "\n&nbsp;\n")
        if e.get("full_sig") or r.random() < 0.4:
            body += f"\n[cid:image{r.randint(1, 3):03d}.png@01DA{cid}]"
        if r.random() < 0.7:
            co = self.bco if e["who"] == "b" else self.sco
            body += "\n\n" + (disc_b if e["who"] == "b" else disc_s).format(co=co, city=self.city)
        if r.random() < 0.15:
            body += "\n\nGet Outlook for Android<https://aka.ms/AAb9ysg>"
        parts.append(hdr + body)
    return r.choice(["\n\n________________________________\n\n", "\n\n\n", "\n\n-----Original Message-----\n"]).join(parts)


def render_partial(self):
    r = self.rng
    parts = []
    for k, e in enumerate(self.emails):
        txt = f"From: {e['frm'][0]} <{e['frm'][1]}>\nTo: {e['to'][0]} <{e['to'][1]}>\nDate: {self.fh(e['dt'])}\nSubject: {e['subject']}\n\n{e['body']}"
        if k > 0 and r.random() < 0.8:
            prev = self.emails[k - 1]
            lines = prev["body"].splitlines()
            n = r.randint(2, max(2, min(len(lines), 9)))
            ql = lines[:n]
            cut = ql[-1]
            if len(cut) > 12:
                ql[-1] = cut[:r.randint(5, len(cut) - 4)].rstrip() + "..."
            else:
                ql.append("...")
            tail = r.choice(["", "[Quoted text hidden]", "[Message clipped]", "-- older messages trimmed --"])
            txt += (f"\n\nOn {self.fh(prev['dt'])}, {prev['frm'][0]} <{prev['frm'][1]}> wrote:\n" +
                    "\n".join(("> " + l) if l else ">" for l in ql) + (f"\n{tail}" if tail else ""))
        parts.append(txt)
    return self.sep.join(parts)


for _f in (build_v3, table_block, ev_amend3, _amend_whatsapp, add_parties, render_multi, render_html, render_partial):
    setattr(Thread, _f.__name__, _f)


# ----------------------------------------------------------------------------------------------- fields
D = {
    "quote": "The supplier's quotation number.",
    "po": "The buyer's purchase order number in force at the end of the thread (not a cancelled one).",
    "cpo": "An earlier purchase order number that was cancelled and replaced, if any.",
    "po_date": "Date the order was placed, ISO 8601 (YYYY-MM-DD).",
    "city": "City the goods are to be delivered to.",
    "deliv": "Delivery date as finally agreed (after any revision), ISO 8601 (YYYY-MM-DD).",
    "deliv0": "The earlier delivery date, only if it was later revised; ISO 8601 (YYYY-MM-DD).",
    "adv": "Advance payment as a percentage (e.g. 20 for 20%). Give a JSON number without currency symbols, units or thousands separators.",
    "company": "Company name exactly as written.", "contact": "Contact person's full name.",
    "email": "Contact person's email address.", "phone": "Phone number exactly as written.",
    "value": "Value of the final order in INR: sum of final quantity x final unit price over items not cancelled. Give a JSON number without currency symbols, units or thousands separators.",
    "ncanc": "Number of items cancelled during the thread. Give a JSON integer.",
    "units": "Sum of the final quantities of items not cancelled. Give a JSON number without currency symbols, units or thousands separators.",
    "cval": "Value in INR of the items that were cancelled, at the quantity and price agreed before cancellation; 0 if none. Give a JSON number without currency symbols, units or thousands separators.",
    "disc": "Total saving from renegotiated unit prices: (quoted price - final price) x final quantity, summed; 0 if none. Give a JSON number without currency symbols, units or thousands separators.",
    "top": "Description, exactly as written, of the item not cancelled with the highest final unit price.",
    "days": "Days from the order date to the final delivery date. Give a JSON integer.",
    "nchg": "Number of items (not cancelled) whose quantity or unit price changed during the thread. Give a JSON integer.",
    "nrep": "Number of distinct people who sent at least one reply in the thread (every email after the first one counts as a reply; count each person once). Give a JSON integer.",
    "namend": "Number of changes to the order agreed after the purchase order was first issued: each accepted quantity change, unit-price change, item cancellation or delivery-date revision counts as one; declined requests do not count. Give a JSON integer.",
    "span": "Days between the date of the first email and the date of the last email in the thread. Give a JSON integer.",
}
NAMES = {
    "quote": ["quotation_ref", "quote_number"], "po": ["po_number", "purchase_order_number"],
    "cpo": ["cancelled_po_number", "superseded_po_number"], "po_date": ["po_date", "order_date"],
    "city": ["ship_to_city", "delivery_city"], "deliv": ["delivery_date", "final_delivery_date"],
    "deliv0": ["initial_delivery_date", "original_delivery_date"], "adv": ["advance_percent", "advance_payment_percent"],
    "value": ["final_order_value", "order_value_inr"], "ncanc": ["items_cancelled", "cancelled_item_count"],
    "units": ["total_units", "total_final_quantity"], "cval": ["cancelled_items_value", "value_of_cancelled_items"],
    "disc": ["discount_won", "renegotiation_saving"], "top": ["most_expensive_item", "highest_priced_item"],
    "days": ["days_order_to_delivery", "lead_time_days"], "nchg": ["changed_item_count", "items_changed"],
    "nrep": ["distinct_repliers", "people_who_replied"], "namend": ["amendment_count", "changes_after_po"],
    "span": ["thread_span_days", "days_first_to_last_email"],
}
TYPES = {"adv": "number", "value": "number", "units": "number", "cval": "number", "disc": "number",
         "ncanc": "integer", "days": "integer", "nchg": "integer", "nrep": "integer", "namend": "integer", "span": "integer"}


def compute(t):
    """Computed figures from final thread state (used for GT and for the independent self-check)."""
    live = [it for it in t.items if not it["cancelled"]]
    canc = [it for it in t.items if it["cancelled"]]
    out = {
        "value": num(sum(it["qty"] * it["price"] for it in live)),
        "ncanc": len(canc),
        "units": num(sum(it["qty"] for it in live)),
        "cval": num(sum(it["cval"] for it in canc)),
        "disc": num(sum((it["qp"] - it["price"]) * it["qty"] for it in live)),
        "top": max(live, key=lambda it: it["price"])["desc"],
        "nchg": sum(1 for it in live if it["qty"] != it["qq"] or it["price"] != it["qp"]),
    }
    out["days"] = (t.deliv - t.po_date).days if t.po_cancelled is None else None
    if t.style in V3_STYLES:
        out["nrep"] = len({e["frm"][0] for e in t.emails[1:]})
        out["namend"] = sum(1 for x in t.log if x.get("post") and x["k"] in ("qty", "price", "cancel", "deliv"))
        out["span"] = (t.emails[-1]["dt"].date() - t.emails[0]["dt"].date()).days
    return out


QUESTIONS = ["Read the email exchange and fill in the final order information.", "Extract the order details from this email thread.",
             "What was finally agreed in this order thread? Use the schema."]


def build_fields(t, rng):
    c = compute(t)
    facts = {
        "quote": t.qt, "po": t.po, "cpo": t.po_cancelled, "po_date": t.po_date.isoformat() if t.po_cancelled is None else None,
        "city": t.city, "deliv": t.deliv.isoformat(), "deliv0": t.deliv_initial.isoformat() if t.deliv_initial else None,
        "adv": t.adv if t.adv_stated else None,
    }
    fact_keys = list(facts)
    if t.po_cancelled is not None:
        fact_keys.remove("po_date")
    null_keys = [k for k in fact_keys if facts[k] is None]
    val_keys = [k for k in fact_keys if facts[k] is not None]
    comp_keys = [k for k in c if c[k] is not None]
    n_comp = rng.randint(4, min(7, len(comp_keys)))
    comp_sel = rng.sample(comp_keys, n_comp)
    if t.style in V3_STYLES:
        new = [k for k in ("nrep", "namend", "span") if k not in comp_sel]
        for k in rng.sample(new, min(len(new), rng.choice([1, 2, 2, 3]))):
            comp_sel[rng.randrange(len(comp_sel))] = k
        comp_sel = list(dict.fromkeys(comp_sel))
    n_null = min(len(null_keys), rng.choice([1, 1, 2, 2, 3]))
    sel_null = rng.sample(null_keys, n_null)
    # contacts block (sometimes), with null phone if absent
    contact_fields = []
    total_target = rng.randint(8, 14)
    room = total_target - n_comp - n_null - 1
    if rng.random() < 0.25 and room >= 3 and t.style != "multiparty":
        grp = rng.choice(["customer", "purchaser", "buyer"])
        opts = [("company_name", "company", t.bco), ("contact_name", "contact", t.buyer), ("email", "email", t.bmail),
                ("phone", "phone", t.bphone)]
        for key, dk, v in rng.sample(opts, rng.randint(2, min(3, room))):
            contact_fields.append(Field((grp, key), "string", D[dk], v))
        if rng.random() < 0.4 and room - len(contact_fields) >= 2:
            sopts = [("company", "company", t.sco), ("email_address", "email", t.smail), ("phone_number", "phone", t.sphone)]
            for key, dk, v in rng.sample(sopts, rng.randint(1, min(2, room - len(contact_fields) - 1))):
                contact_fields.append(Field(("seller", key), "string", D[dk], v))
    n_val = max(1, total_target - n_comp - n_null - len(contact_fields))
    sel_val = rng.sample(val_keys, min(len(val_keys), n_val))
    order = [k for k in fact_keys if k in sel_val or k in sel_null]
    fields = []
    for k in order:
        fields.append(Field((rng.choice(NAMES[k]),), TYPES.get(k, "string"), D[k], facts[k]))
    fields = fields[:1] + contact_fields + fields[1:] if contact_fields and rng.random() < 0.5 else fields + contact_fields
    ck = [k for k in c if k in comp_sel]
    for k in ck:
        fields.append(Field(("computed", rng.choice(NAMES[k])), TYPES.get(k, "string"), D[k], c[k]))
    return fields, c


STYLES_TRAIN = ["rfq_amend", "po_reissue", "renegotiate", "reschedule"]
STYLE_DEV = "forwarded"


def gen_one(rng, split, idx, name, styles=None):
    for _ in range(50):
        style = STYLE_DEV if split == "dev" else rng.choice(styles or STYLES_TRAIN)
        t = Thread(rng, style)
        if not t.build():
            continue
        ctx = t.render()
        if not ((3500 <= len(ctx) <= 9500) if style not in V3_STYLES else (3000 <= len(ctx) <= 16000)):
            continue
        fields, _ = build_fields(t, rng)
        tags = {"src": name, "family": "email", "layout": "order_thread", "style": style, "modality": "text"}
        rec = make_record(f"{name}-{idx:05d}", ctx, rng.choice(QUESTIONS), fields, tags, rng)
        tags["schema_cx"] = "hard" if any(isinstance(v, dict) for v in rec["ground_truth"].values()) else "medium"
        rec["_thread"] = t
        return rec
    raise RuntimeError("could not build thread")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "dev"], default="train")
    ap.add_argument("--styles", default=",".join(STYLES_TRAIN + V3_STYLES),
                    help="comma list of train styles (default: all train styles; old v1/v2 = rfq_amend,po_reissue,renegotiate,reschedule)")
    a = ap.parse_args()
    styles = [x for x in a.styles.split(",") if x]
    assert all(x in STYLES_TRAIN + V3_STYLES for x in styles), styles
    rng = random.Random(a.seed * 1000003 + (777 if a.split == "dev" else 0))
    od = ROOT / "data" / ("pool" if a.split == "train" else "dev")
    od.mkdir(parents=True, exist_ok=True)
    with open(od / f"{a.out}.jsonl", "w") as f:
        for i in range(a.n):
            rec = gen_one(rng, a.split, i, a.out, styles)
            rec.pop("_thread")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {a.n} -> {od / (a.out + '.jsonl')}")


if __name__ == "__main__":
    main()
