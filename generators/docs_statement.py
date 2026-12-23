"""Synthetic bank-statement extraction data (pure Python, exact computed GT).

Mimics the *style* of the practice `image` config (OCR'd Indian bank statements) without copying any practice row:
account/bank facts (bank, branch, IFSC, MICR, account no, holders, nomination, period, balances) + computed
"analysis" figures over the transaction rows (UPI/ATM/SMS-charge totals, month totals, extremes and their dates,
threshold counts, balance change).  Running balances are always consistent.

Layouts (train): narration_table, debit_credit_cols, drcr_amount, ledger_long, ocr_flat;
  v3 (longer, more aggregates): hdfc_table, icici_remarks, drcr_suffix, passbook_fixed, csv_export, multipage_ocr.
Held-out (dev only): month_sections.

  python generators/docs_statement.py --n 2500 --seed 1 --out stmt_v1 --split train
  python generators/docs_statement.py --n 150 --seed 1 --out stmt_dev --split dev
  python generators/docs_statement.py --n 5000 --seed 3301 --out stmt_v3 --split train --layouts hdfc_table,icici_remarks,drcr_suffix,passbook_fixed,csv_export,multipage_ocr
"""
import calendar
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docs_invoice as inv  # noqa: E402
from docs_invoice import Field, inr, r2, fmt_d, NUM, INT, thr_txt, build_record, ocr_noise, wrap, FIRSTS, SURNAMES, STATES, STREETS  # noqa: E402

BANKS = [("HDFC BANK", "HDFC Bank", "HDFC"), ("ICICI BANK", "ICICI Bank", "ICIC"), ("AXIS BANK", "Axis Bank", "UTIB"),
         ("STATE BANK OF INDIA", "State Bank of India", "SBIN"), ("KOTAK MAHINDRA BANK", "Kotak Mahindra Bank", "KKBK"),
         ("PUNJAB NATIONAL BANK", "Punjab National Bank", "PUNB"), ("BANK OF BARODA", "Bank of Baroda", "BARB"),
         ("IDFC FIRST BANK", "IDFC FIRST Bank", "IDFB"), ("YES BANK", "Yes Bank", "YESB"), ("CANARA BANK", "Canara Bank", "CNRB"),
         ("UNION BANK OF INDIA", "Union Bank of India", "UBIN"), ("INDUSIND BANK", "IndusInd Bank", "INDB"),
         ("FEDERAL BANK", "Federal Bank", "FDRL"), ("BANK OF INDIA", "Bank of India", "BKID")]
AREAS = ["MG Road", "Main Branch", "Industrial Area", "Civil Lines", "Camp", "Station Road", "Main", "Market Yard",
         "Cantonment", "Railway Road", "Bus Stand Road", "City Centre", "Collectorate", "Town Hall", "Fort", "Ring Road"]
MERCHANTS = [("SWIGGY", "swiggy"), ("ZOMATO", "zomato"), ("BIGBASKET", "bigbasket"), ("BLINKIT", "blinkit"), ("ZEPTO", "zepto"),
             ("AMAZON PAY", "amazonpay"), ("FLIPKART", "flipkart"), ("IRCTC", "irctc"), ("JIO PREPAID", "jio"),
             ("AIRTEL POSTPAID", "airtel"), ("BESCOM", "bescom"), ("MSEDCL", "msedcl"), ("INDRAPRASTHA GAS", "igl"),
             ("UBER INDIA", "uber"), ("OLA CABS", "olacabs"), ("RAPIDO", "rapido"), ("DMART", "dmart"), ("RELIANCE SMART", "reliancesmart"),
             ("PHARMEASY", "pharmeasy"), ("APOLLO PHARMACY", "apollopharmacy"), ("BOOKMYSHOW", "bookmyshow"), ("MYNTRA", "myntra"),
             ("CROMA", "croma"), ("DECATHLON", "decathlon"), ("LIC PREMIUM", "licindia"), ("HP PETROL PUMP", "hppay"),
             ("CHAI POINT", "chaipoint"), ("KIRANA STORE", "kiranastore"), ("SHREE SWEETS", "shreesweets"), ("URBAN COMPANY", "urbanclap")]
PSPS = ["ybl", "okaxis", "oksbi", "okicici", "okhdfcbank", "paytm", "axl", "ibl", "upi"]
ATM_LOC = ["MG ROAD", "SECTOR 17", "CP NEW DELHI", "BANDRA W", "KORAMANGALA", "SALT LAKE", "ANNA NAGAR", "HITECH CITY",
           "ASHRAM ROAD", "HAZRATGANJ", "CIVIL LINES", "FC ROAD", "VASHI", "BHOSARI"]
EMI = ["BAJAJ FINANCE EMI", "HDFC MF SIP", "ICICI PRU", "TATA CAPITAL EMI", "SBI LIFE PREMIUM", "AXIS MF SIP", "HOME LOAN EMI"]
COMPANIES = ["Vertex", "Sahyadri", "Coromandel", "Narmada", "Pinnacle", "Kaveri", "Deccan", "Malwa", "Konark", "Trident",
             "Ganga", "Orbit", "Zenith", "Apex", "Unity", "Himalaya"]
CO_WORDS = ["SOFTWARE", "TEXTILES", "PHARMA", "LOGISTICS", "STEELS", "AGRO", "ELECTRICALS", "INFRA", "FOODS", "TRADERS"]
OTHER_CHG = ["DEBIT CARD ANNUAL FEE", "NEFT CHGS", "CASH HANDLING CHARGES", "MIN BAL CHARGES", "CHEQUE BOOK CHARGES"]

STMT_QUESTIONS = ["Extract the account statement details according to the schema.",
                  "Pull the statement period, balances and transactions from this document.",
                  "Read this bank statement and fill in the requested fields.",
                  "Summarise this statement's account information and transactions in the given JSON structure.",
                  "Fill in the schema from this bank account statement.",
                  "Using the statement below, populate the requested account facts and computed figures."]
V1_LAYOUTS = ["narration_table", "debit_credit_cols", "drcr_amount", "ledger_long", "ocr_flat"]
# v3 train layouts: longer docs (1-4 months, 30-120 rows) + extra aggregate fields (see "v3" section below)
NEW_LAYOUTS = ["hdfc_table", "icici_remarks", "drcr_suffix", "passbook_fixed", "csv_export", "multipage_ocr"]
TRAIN_LAYOUTS = V1_LAYOUTS + NEW_LAYOUTS
DEV_LAYOUT = "month_sections"


def person(rng):
    return f"{rng.choice(FIRSTS)} {rng.choice(SURNAMES)}"


def company_name(rng):
    return f"{rng.choice(COMPANIES).upper()} {rng.choice(CO_WORDS)} {rng.choice(['PVT LTD', 'LTD', 'LLP', 'PRIVATE LIMITED'])}"


def digits(rng, n):
    return str(rng.randint(10 ** (n - 1), 10 ** n - 1))


def make_txn(rng, kind, d, bank4, period_end):
    ref = digits(rng, 12)
    if kind == "upi_dr":
        if rng.random() < 0.6:
            m, h = rng.choice(MERCHANTS)
            vpa = f"{h}@{rng.choice(PSPS)}"
        else:
            m = rng.choice(FIRSTS).upper()
            vpa = f"{m.lower()}{rng.randint(1, 99)}@{rng.choice(PSPS)}"
        amt = r2(rng.choice([rng.uniform(20, 900), rng.uniform(200, 4500), rng.uniform(1000, 15000)]))
        return f"UPI/{ref}/{m}/{vpa}", ref, amt, "D"
    if kind == "upi_cr":
        m = rng.choice(FIRSTS).upper()
        return f"UPI/{ref}/{m}/{m.lower()}{rng.randint(1, 99)}@{rng.choice(PSPS)}", ref, r2(rng.uniform(200, 18000)), "C"
    if kind == "atm":
        return f"ATM WDL/{digits(rng, 4)}/{rng.choice(ATM_LOC)}", digits(rng, 6), float(rng.choice([500, 1000, 2000, 2500, 3000, 5000, 10000, 15000, 20000])) if rng.random() < 0.6 else r2(rng.uniform(500, 20000)), "D"
    if kind == "neft_cr":
        return f"NEFT CR-{rng.choice(['HDFC', 'ICIC', 'SBIN', 'UTIB', 'KKBK'])}0{digits(rng, 4)}-{company_name(rng)}", "N" + digits(rng, 10), r2(rng.uniform(15000, 300000)), "C"
    if kind == "neft_dr":
        return f"NEFT DR-{rng.choice(['HDFC', 'ICIC', 'SBIN', 'UTIB'])}0{digits(rng, 4)}-{person(rng).upper()}", "N" + digits(rng, 10), r2(rng.uniform(5000, 150000)), "D"
    if kind == "rtgs_cr":
        return f"RTGS CR-{rng.choice(['HDFC', 'ICIC', 'SBIN'])}R5{digits(rng, 10)}-{company_name(rng)}", "R" + digits(rng, 10), r2(rng.uniform(200000, 900000)), "C"
    if kind == "imps_dr":
        return f"IMPS/P2A/{ref}/{rng.choice(FIRSTS).upper()}", ref, r2(rng.uniform(500, 50000)), "D"
    if kind == "imps_cr":
        return f"IMPS/P2A/{ref}/{rng.choice(FIRSTS).upper()}", ref, r2(rng.uniform(500, 40000)), "C"
    if kind == "pos":
        m, _ = rng.choice(MERCHANTS)
        return f"POS {digits(rng, 6)}XXXXXX{digits(rng, 4)} {m}", digits(rng, 10), r2(rng.uniform(150, 12000)), "D"
    if kind == "chq":
        no = digits(rng, 6)
        return f"CHQ PAID-{no}-{rng.choice(SURNAMES).upper()}", no, r2(rng.uniform(3000, 150000)), "D"
    if kind == "chq_dep":
        no = digits(rng, 6)
        return f"CLG CHQ DEP-{no}-{rng.choice(['HDFC', 'SBI', 'ICICI', 'PNB'])}", no, r2(rng.uniform(5000, 120000)), "C"
    if kind == "ach":
        return f"ACH D-{rng.choice(EMI)}-{digits(rng, 7)}", "", r2(rng.uniform(1500, 25000)), "D"
    if kind == "sms":
        return "SMS ALERT CHARGES", "", r2(rng.uniform(5, 60)), "D"
    if kind == "chg":
        return rng.choice(OTHER_CHG), "", r2(rng.choice([rng.uniform(50, 300), rng.uniform(300, 900)])), "D"
    if kind == "int":
        return f"INT.PD:{d.replace(day=1).strftime('%d-%m-%Y')} TO {period_end.strftime('%d-%m-%Y')}", "", r2(rng.uniform(80, 2500)), "C"
    if kind == "salary":
        return f"SALARY CREDIT {company_name(rng)}", "", r2(rng.uniform(30000, 260000)), "C"
    if kind == "cash_dep":
        return f"CASH DEPOSIT BY SELF - {rng.choice(ATM_LOC)}", "", r2(rng.uniform(2000, 50000)), "C"
    raise ValueError(kind)


KINDS = [("upi_dr", 34), ("upi_cr", 9), ("atm", 7), ("neft_cr", 5), ("neft_dr", 2), ("rtgs_cr", 1), ("imps_dr", 6),
         ("imps_cr", 2), ("pos", 6), ("chq", 4), ("chq_dep", 2), ("ach", 5), ("sms", 5), ("chg", 2), ("cash_dep", 2)]


def make_doc(rng, v3=False):
    bank_caps, bank_title, b4 = rng.choice(BANKS)
    bank_print = bank_caps if rng.random() < 0.5 else bank_title
    code = rng.choice(list(STATES))
    city = rng.choice(STATES[code][1])
    year = rng.choice([2025, 2026, 2026])
    m0 = rng.randint(1, 12)
    nmon = rng.choice([1, 2, 2, 3, 3, 4] if v3 else [1, 1, 2, 2, 3, 3])
    start = dt.date(year, m0, 1)
    em = (m0 - 1 + nmon - 1) % 12 + 1
    ey = year + (m0 - 1 + nmon - 1) // 12
    end = dt.date(ey, em, calendar.monthrange(ey, em)[1])
    lo, hi = ({1: (40, 85), 2: (65, 120), 3: (80, 120), 4: (90, 120)} if v3 else {1: (20, 70), 2: (40, 105), 3: (60, 120)})[nmon]
    n = rng.randint(lo, hi)
    days = (end - start).days
    dates = sorted(start + dt.timedelta(days=rng.randint(0, days)) for _ in range(n))
    kinds, weights = zip(*KINDS)
    opening = r2(rng.uniform(3000, 600000))
    bal = opening
    tx = []
    salary_months = set()
    for d in dates:
        k = rng.choices(kinds, weights)[0]
        if rng.random() < 0.06 and (d.year, d.month) not in salary_months:
            k = "salary"; salary_months.add((d.year, d.month))
        elif rng.random() < 0.02:
            k = "int"
        k_act = k
        narr, ref, amt, dc = make_txn(rng, k, d, b4, end)
        if dc == "D" and amt > bal - 100:
            if bal > 2000 and rng.random() < 0.5:
                amt = r2(rng.uniform(50, bal / 2))
            else:
                k_act = rng.choice(["neft_cr", "salary", "imps_cr", "upi_cr"])  # same draw order as before
                narr, ref, amt, dc = make_txn(rng, k_act, d, b4, end)
        bal = r2(bal + amt if dc == "C" else bal - amt)
        vd = d + dt.timedelta(days=1) if (k in ("chq", "chq_dep") and rng.random() < 0.5) else d
        tx.append(dict(date=d, vdate=vd, narr=narr, ref=ref, amt=amt, dc=dc, bal=bal, kind=k_act))  # kind = kind actually rendered
    masked = rng.random() < 0.35
    acct = digits(rng, rng.choice([11, 12, 14, 15, 16]))
    acct_print = ("X" * (len(acct) - 4) + acct[-4:]) if masked else acct
    nomination = rng.choice(["Registered", "Not Registered", "Registered", None])
    nominee = person(rng) if nomination == "Registered" and rng.random() < 0.6 else None
    return dict(bank=bank_print, b4=b4, branch=f"{city} {rng.choice(AREAS)}", city=city, code=code,
                ifsc=f"{b4}0{digits(rng, 6)[:6]}", micr=digits(rng, 9) if rng.random() < 0.65 else None,
                cif=digits(rng, rng.choice([8, 9])) if rng.random() < 0.6 else None, acct=acct_print,
                holder=person(rng), joint=person(rng) if rng.random() < 0.3 else None, nomination=nomination,
                nominee=nominee, atype=rng.choice(["Savings", "Savings", "Current"]),
                open_date=dt.date(rng.randint(2008, 2023), rng.randint(1, 12), rng.randint(1, 28)) if rng.random() < 0.6 else None,
                addr=f"{rng.randint(1, 999)}, {rng.choice(STREETS)}", pin=str(rng.randint(110001, 855999)),
                start=start, end=end, nmon=nmon, opening=opening, closing=bal, tx=tx)


# ----------------------------------------------------------------- rendering
class R:
    def __init__(self, rng, dstyles):
        self.rng = rng
        self.ds = rng.choice(dstyles)
        self.ns = rng.choice(["indian", "indian", "western", "plain"])

    def d(self, x):
        return fmt_d(x, self.ds)

    def n(self, x):
        return inr(x, self.rng, self.ns)


def _atype_txt(doc, rng):
    return rng.choice([f"{doc['atype'].upper()} ACCOUNT", doc["atype"], f"{doc['atype']} Account", f"{doc['atype'].upper()} - REGULAR"])


def _header_kv(doc, rr, sep=" : "):
    rng = rr.rng
    h = [f"Account Branch{sep}{doc['branch']}" if rng.random() < 0.5 else f"Branch{sep}{doc['branch']}",
         doc["holder"] if rng.random() < 0.5 else f"Account Name{sep}{doc['holder']}"]
    if doc["joint"]:
        h.append(f"{rng.choice(['JOINT HOLDERS', 'Joint Holder', 'Second Holder'])}{sep}{doc['joint']}")
    h.append(f"{rng.choice(['Account No', 'A/c No.', 'Account Number'])}{sep}{doc['acct']}")
    if doc["cif"]:
        h.append(f"{rng.choice(['Cust ID', 'CIF No.', 'Customer ID'])}{sep}{doc['cif']}")
    h.append(f"{doc['addr']}, {doc['city']} {doc['pin']}" if rng.random() < 0.5 else f"{doc['addr']}")
    if doc["open_date"]:
        h.append(f"A/C Open Date{sep}{rr.d(doc['open_date'])}")
    ifsc_l = f"{rng.choice(['RTGS/NEFT IFSC', 'IFSC', 'IFS Code'])}{sep}{doc['ifsc']}"
    h.append(ifsc_l + (f" MICR{sep}{doc['micr']}" if doc["micr"] else ""))
    h.append(f"{rng.choice(['Product', 'Account Type'])}{sep}{_atype_txt(doc, rng)}")
    if doc["nomination"]:
        h.append(f"Nomination{sep}{doc['nomination']}" + (f" ({doc['nominee']})" if doc["nominee"] else ""))
    rng.shuffle(h) if rng.random() < 0.3 else None
    return h


def _summary(doc, rr, style):
    D = [t for t in doc["tx"] if t["dc"] == "D"]
    C = [t for t in doc["tx"] if t["dc"] == "C"]
    td, tc = r2(sum(t["amt"] for t in D)), r2(sum(t["amt"] for t in C))
    n = rr.n
    if style == 0:
        return ["STATEMENT SUMMARY :-", "Opening Balance Dr Count Cr Count", "Debits", "Credits Closing Bal",
                n(doc["opening"]), str(len(D)), f"{len(C)} {n(td)} {n(tc)} {n(doc['closing'])}"]
    if style == 1:
        return ["Total Debits", n(td), "Total Credits", n(tc), f"Closing Balance as on {rr.d(doc['end'])}", n(doc["closing"])]
    return [f"Opening Balance: {n(doc['opening'])}", f"Total Withdrawals ({len(D)}): {n(td)}",
            f"Total Deposits ({len(C)}): {n(tc)}", f"Closing Balance: {n(doc['closing'])}"]


def render_narration(doc, rr):
    rng = rr.rng
    per = rng.randint(18, 26)
    o = []
    pages = [doc["tx"][i:i + per] for i in range(0, len(doc["tx"]), per)]
    for pi, pg in enumerate(pages):
        o += [doc["bank"], f"Page No .: {pi + 1}"]
        if pi == 0:
            o += _header_kv(doc, rr)
            o.append(f"Statement of account From : {rr.d(doc['start'])} To : {rr.d(doc['end'])}")
            if rng.random() < 0.6:
                o.append(f"Opening Balance : {rr.n(doc['opening'])}")
        o += ["Date Narration", "Chq./Ref.No. Value Dt Withdrawal Amt. Deposit Amt. " + rng.choice(["Balance", "Closing Balance"])]
        for t in pg:
            a = rr.n(t["amt"])
            ref = (t["ref"] + " ") if t["ref"] else ""
            first = f"{rr.d(t['date'])} {t['narr']}"
            mid = f"{ref}{rr.d(t['vdate'])}"
            if t["dc"] == "D":
                rows = [first, f"{mid} {a}", rr.n(t["bal"])]
            else:
                rows = [first, mid, f"{a} {rr.n(t['bal'])}"]
            if rng.random() < 0.3:
                rows = [rows[0] + " " + rows[1]] + rows[2:]
            o += rows
        o.append("")
    o += _summary(doc, rr, 0)
    o.append(f"Generated On: {rr.d(doc['end'])}. This is a computer generated statement and does not require signature.")
    return "\n".join(o)


def render_dc(doc, rr):
    rng = rr.rng
    per = rng.randint(20, 30)
    pages = [doc["tx"][i:i + per] for i in range(0, len(doc["tx"]), per)]
    sep = rng.choice([" : ", ": "])
    hdr = [doc["bank"], f"Branch: {doc['branch']} IFS Code: {doc['ifsc']}" + (f" MICR Code: {doc['micr']}" if doc["micr"] else "")]
    o = []
    for pi, pg in enumerate(pages):
        o += hdr
        if pi == 0:
            o += ["Account Name", f"{sep}{doc['holder']}"]
            if doc["joint"]:
                o.append(f"Joint Holder{sep}{doc['joint']}")
            o += ["Account Number", f"{sep}{doc['acct']}", "Address", f"{sep}{doc['addr']}, {doc['city']} - {doc['pin']}",
                  f"Account Type{sep}{doc['atype']}"]
            if doc["cif"]:
                o.append(f"Customer ID{sep}{doc['cif']}")
            if doc["open_date"]:
                o.append(f"A/C Open Date{sep}{rr.d(doc['open_date'])}")
            if doc["nomination"]:
                o.append(f"Nomination{sep}{doc['nomination']}" + (f" - Nominee: {doc['nominee']}" if doc["nominee"] else ""))
            o += [f"Balance as on {rr.d(doc['start'])}", f"{sep}{rr.n(doc['opening'])}",
                  f"Account Statement from {rr.d(doc['start'])} to {rr.d(doc['end'])}"]
        o.append("Txn Date Value Date" if rng.random() < 0.6 else "Txn Date\nValue\nDate")
        o += ["Description", "Ref No./Cheque No. Debit Credit Balance"]
        for t in pg:
            a = rr.n(t["amt"])
            line1 = f"{rr.d(t['date'])} {rr.d(t['vdate'])} {t['narr']}"
            if t["dc"] == "D":
                o += [line1, *( [t["ref"]] if t["ref"] else []), a, rr.n(t["bal"])]
            else:
                o += [line1 + (" " + t["ref"] if t["ref"] else ""), f"{a} {rr.n(t['bal'])}"]
        o.append(f"Page {pi + 1} of {len(pages)}")
        o.append("")
    o += _summary(doc, rr, 1)
    o.append("** This is a computer generated statement. Please do not share your OTP, PIN or password with anyone.")
    return "\n".join(o)


def render_drcr(doc, rr):
    rng = rr.rng
    o = [doc["bank"], rng.choice(["ACCOUNT STATEMENT", "Statement of Account", "Customer Account Statement"])]
    o += _header_kv(doc, rr, sep=rng.choice([" : ", ": ", " - "]))
    o.append(f"Period: {rr.d(doc['start'])} to {rr.d(doc['end'])}")
    o.append(f"Opening Balance {rr.n(doc['opening'])} Cr")
    o.append("Date Particulars Ref Amount Dr/Cr Balance")
    for t in doc["tx"]:
        o.append(f"{rr.d(t['date'])} {t['narr']} {t['ref'] or '-'} {rr.n(t['amt'])} {'Dr' if t['dc'] == 'D' else 'Cr'} {rr.n(t['bal'])} Cr")
    o += _summary(doc, rr, 2)
    o.append("End of Statement")
    return "\n".join(o)


def render_ledger(doc, rr):
    rng = rr.rng
    per = rng.randint(12, 20)
    pages = [doc["tx"][i:i + per] for i in range(0, len(doc["tx"]), per)]
    o, bal = [], doc["opening"]
    for pi, pg in enumerate(pages):
        o += [f"{doc['bank']} - {doc['branch']}", f"Page {pi + 1}/{len(pages)}"]
        if pi == 0:
            o += _header_kv(doc, rr)
            o.append(f"Statement Period : {rr.d(doc['start'])} - {rr.d(doc['end'])}")
        o.append("Date Particulars Chq No Withdrawals Deposits Balance")
        o.append(f"{'Opening Balance' if pi == 0 else 'Balance b/f'} {rr.n(bal)}")
        wd = dp = 0.0
        for t in pg:
            w = rr.n(t["amt"]) if t["dc"] == "D" else ""
            dpt = rr.n(t["amt"]) if t["dc"] == "C" else ""
            o.append(" ".join(x for x in [rr.d(t["date"]), t["narr"], t["ref"], w, dpt, rr.n(t["bal"])] if x))
            wd += t["amt"] if t["dc"] == "D" else 0
            dp += t["amt"] if t["dc"] == "C" else 0
            bal = t["bal"]
        o.append(f"Page Total {rr.n(r2(wd))} {rr.n(r2(dp))}")
        if pi < len(pages) - 1:
            o.append(f"Balance c/f {rr.n(bal)}")
        o.append("")
    o += _summary(doc, rr, rng.choice([1, 2]))
    return "\n".join(o)


def render_ocr_flat(doc, rr):
    rng = rr.rng
    g = lambda: rng.choice(["", " "])  # noqa: E731
    o = [f"{doc['bank']}{g()}STATEMENT OF ACCOUNT"]
    hk = _header_kv(doc, rr, sep=":")
    for a in range(0, len(hk), 2):
        o.append(g().join(hk[a:a + 2]) if rng.random() < 0.5 else " ".join(hk[a:a + 2]))
    o.append(f"From:{rr.d(doc['start'])}To:{rr.d(doc['end'])} OpeningBalance:{rr.n(doc['opening'])}")
    o.append("DateNarrationRefWithdrawalDepositBalance")
    for t in doc["tx"]:
        o.append(f"{rr.d(t['date'])}{g()}{t['narr']}{g()}{t['ref']} {rr.n(t['amt'])} {rr.n(t['bal'])}".replace("  ", " "))
    o += [" ".join(_summary(doc, rr, 2))]
    return "\n".join(o)


def render_month_sections(doc, rr):  # held-out dev layout
    o = [f"{doc['bank']} | {doc['branch']} | IFSC {doc['ifsc']}" + (f" | MICR {doc['micr']}" if doc["micr"] else "")]
    o.append(f"Customer: {doc['holder']}" + (f" & {doc['joint']}" if doc["joint"] else "") + f" | A/c {doc['acct']} ({doc['atype']})")
    if doc["cif"]:
        o.append(f"CIF {doc['cif']}")
    if doc["nomination"]:
        o.append(f"Nomination: {doc['nomination']}" + (f" - {doc['nominee']}" if doc["nominee"] else ""))
    if doc["open_date"]:
        o.append(f"Account opened {rr.d(doc['open_date'])}")
    o.append(f"Statement covering {rr.d(doc['start'])} through {rr.d(doc['end'])}; balance brought forward {rr.n(doc['opening'])}")
    cur = None
    mo = mi = 0.0
    for t in doc["tx"] + [None]:
        key = (t["date"].year, t["date"].month) if t else None
        if key != cur:
            if cur:
                o.append(f"  Month total: out {rr.n(r2(mo))} / in {rr.n(r2(mi))}")
            if t:
                o += [f"-- {inv.MONTHS[t['date'].month - 1]} {t['date'].year} --", "Posted On | Description | Money Out | Money In | Balance"]
            cur, mo, mi = key, 0.0, 0.0
        if not t:
            break
        a = rr.n(t["amt"])
        o.append(f"{rr.d(t['date'])} | {t['narr']} | {a if t['dc'] == 'D' else ''} | {a if t['dc'] == 'C' else ''} | {rr.n(t['bal'])}")
        mo += t["amt"] if t["dc"] == "D" else 0
        mi += t["amt"] if t["dc"] == "C" else 0
    o.append(f"Balance carried forward {rr.n(doc['closing'])}")
    return "\n".join(o)


RENDER = {"narration_table": (render_narration, ["d_mon_y", "dmy_slash"]),
          "debit_credit_cols": (render_dc, ["dmy_dash", "dmy_slash", "dmy_dash_mon"]),
          "drcr_amount": (render_drcr, ["dmy_slash", "dmy_dash_mon", "d_mon_y", "dmy_dot"]),
          "ledger_long": (render_ledger, ["dmy_dash", "d_mon_y", "dmy_dot", "dmy_dash_mon"]),
          "ocr_flat": (render_ocr_flat, ["d_mon_y", "dmy_slash", "dmy_dash"]),
          "month_sections": (render_month_sections, ["d_mon_y", "iso", "dmy_slash", "mon_d_y"])}

# ----------------------------------------------------------------- fields
OBJ_DESC = {"account": "The account this statement is for.", "account_details": "The account this statement is for.",
            "statement_period": "The period covered by the statement.", "period": "The period covered by the statement.",
            "balances": "Balances and totals for the period.", "summary": "Balances and totals for the period.",
            "account_summary": "Balances and totals for the period.",
            "analysis": "Figures worked out from the transaction rows.", "computed_figures": "Figures worked out from the transaction rows."}
ENUMS = {"account_type": ["Savings", "Current"]}
EXTRA_COMP = {"upi_debit_count", "interest_credited", "neft_credit_total", "date_of_largest_credit", "highest_balance",
              "atm_withdrawal_count", "last_month_debit_total", "cheque_payments_total"}


def computed_fields(doc, rng):
    T = doc["tx"]
    D = [t for t in T if t["dc"] == "D"]
    C = [t for t in T if t["dc"] == "C"]
    m1 = (doc["start"].year, doc["start"].month)
    ym = lambda t: (t["date"].year, t["date"].month)  # noqa: E731
    sm = (m1[0] + m1[1] // 12, m1[1] % 12 + 1)
    lm = (doc["end"].year, doc["end"].month)
    out = []
    a = out.append
    thr = rng.choice([2000, 5000, 5000, 10000, 25000])
    a(Field(("computed", rng.choice(["count_large_debits", f"debits_{thr // 1000}k_or_more" if thr >= 10000 else f"debits_{thr}_or_more"])), "integer",
            f"Number of debits of {thr_txt(thr)} or more." + INT, sum(1 for t in D if t["amt"] >= thr)))
    a(Field(("computed", rng.choice(["atm_withdrawal_total", "total_atm_withdrawals"])), "number",
            "Sum of all ATM withdrawals in the period; 0 if none." + NUM, r2(sum(t["amt"] for t in D if t["narr"].startswith("ATM WDL")))))
    a(Field(("computed", rng.choice(["first_month_debit_total", "debits_in_first_month"])), "number",
            "Sum of debits dated in the first calendar month of the statement period." + NUM, r2(sum(t["amt"] for t in D if ym(t) == m1))))
    thr2 = rng.choice([10000, 10000, 20000, 50000])
    a(Field(("computed", rng.choice(["count_large_transactions", f"transactions_{thr2 // 1000}k_or_more"])), "integer",
            f"Number of transactions (debit or credit) of {thr_txt(thr2)} or more." + INT, sum(1 for t in T if t["amt"] >= thr2)))
    upi = r2(sum(t["amt"] for t in D if t["narr"].startswith("UPI/")))
    a(Field(("computed", rng.choice(["upi_debit_total", "total_upi_payments"])), "number",
            "Sum of all UPI debits (narration starting UPI/) in the period." + NUM, upi))
    a(Field(("computed", rng.choice(["net_change", "balance_change"])), "number",
            "Closing balance minus opening balance (negative if it fell)." + NUM, r2(doc["closing"] - doc["opening"])))
    low = min(T, key=lambda t: t["bal"])
    lows = [t for t in T if t["bal"] == low["bal"]]
    if len({t["date"] for t in lows}) == 1:
        a(Field(("computed", rng.choice(["lowest_balance_date", "date_of_minimum_balance"])), "string",
                "Date of the transaction after which the balance was lowest, ISO 8601 (YYYY-MM-DD).", low["date"].isoformat()))
    a(Field(("computed", "lowest_balance"), "number", "Lowest running balance after any transaction in the period." + NUM, low["bal"]))
    bd = max(D, key=lambda t: t["amt"])
    if sum(1 for t in D if t["amt"] == bd["amt"] and t["date"] != bd["date"]) == 0:
        a(Field(("computed", "date_of_largest_debit"), "string", "Date of the single largest debit, ISO 8601 (YYYY-MM-DD).", bd["date"].isoformat()))
    a(Field(("computed", rng.choice(["other_debits_total", "non_upi_debit_total"])), "number",
            "Sum of all debits that are not UPI payments." + NUM, r2(sum(t["amt"] for t in D if not t["narr"].startswith("UPI/")))))
    a(Field(("computed", rng.choice(["bank_charges_total", "sms_charges_total", "charges_total"])), "number",
            "Sum of SMS alert charges debited in the period; 0 if none." + NUM, r2(sum(t["amt"] for t in D if t["narr"] == "SMS ALERT CHARGES"))))
    a(Field(("computed", rng.choice(["credits_in_second_month", "second_month_credit_total"])), "number",
            "Sum of credits dated in the second calendar month of the period; 0 if the period has only one month." + NUM,
            r2(sum(t["amt"] for t in C if ym(t) == sm)) if doc["nmon"] > 1 else 0))
    if C:
        bc = max(C, key=lambda t: t["amt"])
        a(Field(("computed", rng.choice(["biggest_credit_amount", "largest_credit"])), "number", "Amount of the single largest credit." + NUM, bc["amt"]))
        if sum(1 for t in C if t["amt"] == bc["amt"] and t["date"] != bc["date"]) == 0:
            a(Field(("computed", "date_of_largest_credit"), "string", "Date of the single largest credit, ISO 8601 (YYYY-MM-DD).", bc["date"].isoformat()))
    # extras
    a(Field(("computed", "upi_debit_count"), "integer", "Number of UPI debits (narration starting UPI/)." + INT, sum(1 for t in D if t["narr"].startswith("UPI/"))))
    a(Field(("computed", "interest_credited"), "number", "Total interest credited in the period; 0 if none." + NUM,
            r2(sum(t["amt"] for t in C if t["narr"].startswith("INT.PD")))))
    a(Field(("computed", "neft_credit_total"), "number", "Sum of all NEFT credits in the period; 0 if none." + NUM,
            r2(sum(t["amt"] for t in C if t["narr"].startswith("NEFT CR")))))
    a(Field(("computed", "highest_balance"), "number", "Highest running balance after any transaction in the period." + NUM, max(t["bal"] for t in T)))
    a(Field(("computed", "atm_withdrawal_count"), "integer", "Number of ATM withdrawals in the period." + INT, sum(1 for t in D if t["narr"].startswith("ATM WDL"))))
    a(Field(("computed", "last_month_debit_total"), "number", "Sum of debits dated in the last calendar month of the statement period." + NUM,
            r2(sum(t["amt"] for t in D if ym(t) == lm))))
    a(Field(("computed", "cheque_payments_total"), "number", "Sum of cheque payments (narration starting CHQ PAID) in the period; 0 if none." + NUM,
            r2(sum(t["amt"] for t in D if t["narr"].startswith("CHQ PAID")))))
    return out


def fact_fields(doc, rng):
    D = [t for t in doc["tx"] if t["dc"] == "D"]
    C = [t for t in doc["tx"] if t["dc"] == "C"]
    singles = [Field((rng.choice(["bank_name", "bank"]),), "string", "Name of the bank issuing the statement, exactly as printed.", doc["bank"]),
               Field((rng.choice(["branch_name", "home_branch"]),), "string", "Branch name exactly as printed.", doc["branch"]),
               Field((rng.choice(["ifsc", "ifsc_code"]),), "string", "11-character IFSC code of the branch.", doc["ifsc"]),
               Field((rng.choice(["micr", "micr_code"]),), "string", "9-digit MICR code.", doc["micr"])]
    nested = rng.random() < 0.65
    ag = rng.choice(["account", "account_details"])

    def af(leaf, typ, desc, val, grp=ag):
        return Field((grp, leaf) if nested else (f"{grp}_{leaf}",), typ, desc, val)
    acct = [af(rng.choice(["account_number", "account_no"]), "string", "Account number exactly as printed, including any masking characters.", doc["acct"]),
            af(rng.choice(["holder_name", "account_holder", "customer_name"]), "string", "Primary account holder's name exactly as printed.", doc["holder"]),
            af(rng.choice(["joint_holder", "second_holder"]), "string", "Joint account holder's name, if any.", doc["joint"]),
            af(rng.choice(["nomination", "nominee_status"]), "string", "Nomination status exactly as printed.", doc["nomination"]),
            af(rng.choice(["customer_id", "cif_number"]), "string", "Customer ID / CIF number as a string.", doc["cif"]),
            af("account_type", "string", "Type of account.", doc["atype"]),
            af("nominee_name", "string", "Nominee's name exactly as printed.", doc["nominee"]),
            af("account_open_date", "string", "Date the account was opened, ISO 8601 (YYYY-MM-DD).", doc["open_date"].isoformat() if doc["open_date"] else None)]
    pg = rng.choice(["statement_period", "period"])
    per = [af(rng.choice(["start_date", "from_date"]), "string", "First date of the period, ISO 8601 (YYYY-MM-DD).", doc["start"].isoformat(), pg),
           af(rng.choice(["end_date", "to_date"]), "string", "Last date of the period, ISO 8601 (YYYY-MM-DD).", doc["end"].isoformat(), pg)]
    bg = rng.choice(["balances", "summary", "account_summary"])
    bal = [af("opening_balance", "number", "Balance at the start of the period." + NUM, doc["opening"], bg),
           af("closing_balance", "number", "Balance at the end of the period." + NUM, doc["closing"], bg),
           af(rng.choice(["total_debits", "total_withdrawals"]), "number", "Sum of all debits in the period." + NUM, r2(sum(t["amt"] for t in D)), bg),
           af(rng.choice(["total_credits", "total_deposits"]), "number", "Sum of all credits in the period." + NUM, r2(sum(t["amt"] for t in C)), bg),
           af(rng.choice(["debit_count", "number_of_debits"]), "integer", "Number of debit transactions." + INT, len(D), bg),
           af(rng.choice(["credit_count", "number_of_credits"]), "integer", "Number of credit transactions." + INT, len(C), bg)]
    units = [[f] for f in singles] + [[f] for f in acct]
    groups = [per if rng.random() < 0.7 else [rng.choice(per)], rng.sample(bal, rng.randint(1, 3))]
    return units, groups


def select_fields(doc, rng):
    units, groups = fact_fields(doc, rng)
    comp = computed_fields(doc, rng)
    n_comp = rng.randint(4, 8)
    total = rng.randint(max(8, n_comp + 3), 16)
    n_fact = total - n_comp
    nulls = [u for u in units if u[0].value is None]
    full = [u for u in units if u[0].value is not None]
    rng.shuffle(nulls); rng.shuffle(full)
    chosen, cnt = [], 0
    for u in nulls[:rng.choice([1, 1, 2, 2, 3])]:
        chosen.append(u); cnt += 1
    gsel = [g for g in groups if rng.random() < 0.6]
    for g in gsel:
        if cnt + len(g) <= n_fact:
            chosen.append(g); cnt += len(g)
    for u in full:
        if cnt >= n_fact:
            break
        chosen.append(u); cnt += 1
    facts = [f for u in chosen for f in u]
    main = [f for f in comp if f.path[-1] not in EXTRA_COMP]
    extra = [f for f in comp if f.path[-1] in EXTRA_COMP]
    pool = rng.sample(main, min(len(main), n_comp))
    if rng.random() < 0.35:
        pool[-1] = rng.choice(extra)
    out = facts + pool
    rng.shuffle(out)
    if rng.random() < 0.7:
        out = [f for f in out if f.path[0] != "computed"] + [f for f in out if f.path[0] == "computed"]
    return out, len(pool)


def gen_one(rid, rng, layout, name):
    if layout in NEW_LAYOUTS:
        return gen_one_v3(rid, rng, layout, name)
    doc = make_doc(rng)
    fields, n_comp = select_fields(doc, rng)
    fn, ds = RENDER[layout]
    rr = R(rng, ds)
    ctx = fn(doc, rr)
    scanned = rng.random() < 0.3 and layout != "ocr_flat"
    if scanned:
        prot = [f.value for f in fields if isinstance(f.value, str)] + [doc["holder"], doc["bank"]]
        ctx = ocr_noise(ctx, rng, protect=prot)
    tags = {"src": name, "family": "statement", "layout": layout, "schema_cx": "hard" if n_comp >= 5 else "medium",
            "modality": "image", "scanned": scanned}
    return build_record(rid, ctx, rng.choice(STMT_QUESTIONS), fields, tags, rng, OBJ_DESC, ENUMS, {})


# ================================================================= v3: new layouts + more aggregate fields
# Only the NEW_LAYOUTS use this path (make_doc(v3=True), select_fields_v3); the v1/v2 layouts keep their exact RNG stream.
def _yy(d):
    return f"{d.day:02d}/{d.month:02d}/{d.year % 100:02d}"


def _months(doc):
    y, m, out = doc["start"].year, doc["start"].month, []
    while (y, m) <= (doc["end"].year, doc["end"].month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _hdr_lines(doc, rr):
    """All account facts, laid out as label/value pairs (two per line half the time)."""
    rng = rr.rng
    h = _header_kv(doc, rr, sep=rng.choice([" : ", ": ", " :", " - "]))
    if rng.random() < 0.5:
        return [f"{h[i]}{' ' * rng.randint(3, 12)}{h[i + 1]}" if i + 1 < len(h) else h[i] for i in range(0, len(h), 2)]
    return h


def _period_line(doc, rr):
    return rr.rng.choice([f"Statement From : {rr.d(doc['start'])} To : {rr.d(doc['end'])}",
                          f"Statement of account for the period {rr.d(doc['start'])} to {rr.d(doc['end'])}",
                          f"Period : {rr.d(doc['start'])} - {rr.d(doc['end'])}",
                          f"Transactions from {rr.d(doc['start'])} to {rr.d(doc['end'])}"])


def _totals(doc):
    D = [t for t in doc["tx"] if t["dc"] == "D"]
    C = [t for t in doc["tx"] if t["dc"] == "C"]
    return D, C, r2(sum(t["amt"] for t in D)), r2(sum(t["amt"] for t in C))


def render_hdfc_table(doc, rr):
    """HDFC-style pipe table: Date | Narration | Chq./Ref.No. | Value Dt | Withdrawal Amt. | Deposit Amt. | Closing Balance."""
    rng = rr.rng
    short = rng.random() < 0.5
    dd = _yy if short else rr.d
    per = rng.randint(24, 38)
    pages = [doc["tx"][i:i + per] for i in range(0, len(doc["tx"]), per)]
    sep = rng.choice([" | ", "|", "  "])
    head = sep.join(["Date", "Narration", "Chq./Ref.No.", "Value Dt", "Withdrawal Amt.", "Deposit Amt.", "Closing Balance"])
    o = []
    for pi, pg in enumerate(pages):
        o += [f"{doc['bank']}{' ' * rng.randint(4, 20)}Page No .: {pi + 1}"]
        if pi == 0:
            o += _hdr_lines(doc, rr) + [_period_line(doc, rr)]
            if rng.random() < 0.5:
                o.append(f"Opening Balance : {rr.n(doc['opening'])}")
        o += [head, "-" * len(head) if rng.random() < 0.6 else ""]
        for t in pg:
            a = rr.n(t["amt"])
            narr = wrap(t["narr"], rng.choice([28, 34, 40])) if rng.random() < 0.5 else [t["narr"]]
            o.append(sep.join([dd(t["date"]), narr[0], t["ref"] or "-", dd(t["vdate"]), a if t["dc"] == "D" else "",
                               a if t["dc"] == "C" else "", rr.n(t["bal"])]))
            o += [f"{' ' * 9}{x}" for x in narr[1:]]
        o.append("")
    D, C, td, tc = _totals(doc)
    o += ["STATEMENT SUMMARY :-", sep.join(["Opening Balance", "Dr Count", "Cr Count", "Debits", "Credits", "Closing Bal"]),
          sep.join([rr.n(doc["opening"]), str(len(D)), str(len(C)), rr.n(td), rr.n(tc), rr.n(doc["closing"])])]
    o.append(rng.choice(["Generated By: SYSTEM", "Requesting Branch Code: NET", "*Closing balance includes funds earmarked for hold and uncleared funds"]))
    o.append("Contents of this statement will be considered correct if no error is reported within 30 days of receipt of statement.")
    return "\n".join(o)


ICICI_LEGEND = ["Legends Used in Account Statement", "UPI - Unified Payments Interface", "NEFT - National Electronic Funds Transfer",
                "IMPS - Immediate Payment Service", "ATM WDL - ATM Cash Withdrawal", "CLG - Clearing", "INT.PD - Interest Paid",
                "ACH - Automated Clearing House", "POS - Point of Sale"]


def render_icici_remarks(doc, rr):
    """ICICI-style: S No. / Value Date / Transaction Date / Cheque Number / Transaction Remarks / Withdrawal / Deposit / Balance."""
    rng = rr.rng
    sep = rng.choice(["  ", "\t", " "])
    o = [doc["bank"], rng.choice(["DETAILED STATEMENT", "Account Statement", "Statement of Transactions"])]
    o += _hdr_lines(doc, rr)
    o.append(f"Statement of Transactions in {doc['atype']} Account Number: {doc['acct']} for the period "
             f"{rr.d(doc['start'])} - {rr.d(doc['end'])}")
    o.append(f"Opening Balance{sep}{rr.n(doc['opening'])}" if rng.random() < 0.6 else f"B/F{sep}{rr.n(doc['opening'])}")
    cols = ["S No.", "Value Date", "Transaction Date", "Cheque Number", "Transaction Remarks", "Withdrawal Amount (INR )",
            "Deposit Amount (INR )", "Balance (INR )"]
    o.append(sep.join(cols))
    zero = rng.choice(["0.00", "", "-"])
    for i, t in enumerate(doc["tx"], 1):
        a = rr.n(t["amt"])
        chq = t["ref"] if t["kind"] in ("chq", "chq_dep") else "-"
        o.append(sep.join([str(i), rr.d(t["vdate"]), rr.d(t["date"]), chq, t["narr"], a if t["dc"] == "D" else zero,
                           a if t["dc"] == "C" else zero, rr.n(t["bal"])]))
        if rng.random() < 0.04 and i < len(doc["tx"]):
            o += ["", f"Page {rng.randint(1, 9)}", sep.join(cols)]
    D, C, td, tc = _totals(doc)
    o += ["", sep.join(["Account Summary", "Opening Bal", "Withdrawals", "Deposits", "Closing Bal"]),
          sep.join(["", rr.n(doc["opening"]), rr.n(td), rr.n(tc), rr.n(doc["closing"])])]
    if rng.random() < 0.7:
        o += [""] + ICICI_LEGEND[:rng.randint(4, len(ICICI_LEGEND))]
    o.append("Please do not share your ATM, Debit/Credit card number, PIN and OTP with anyone over mail, SMS, phone call or any other media.")
    return "\n".join(o)


def render_drcr_suffix(doc, rr):
    """Axis/Kotak-style single amount column with Dr/Cr suffixes, balance with Cr suffix."""
    rng = rr.rng
    sfx = rng.choice([("Dr", "Cr", " "), ("(Dr)", "(Cr)", ""), ("DR", "CR", " ")])
    S = lambda x, dc: f"{rr.n(x)}{sfx[2]}{sfx[0] if dc == 'D' else sfx[1]}"  # noqa: E731
    o = [doc["bank"], rng.choice(["Statement of Account", "ACCOUNT STATEMENT", "Account Transaction Statement"])]
    o += _hdr_lines(doc, rr) + [_period_line(doc, rr)]
    o.append(f"OPENING BALANCE{rng.choice([' : ', '  '])}{S(doc['opening'], 'C')}")
    cols = rng.choice([["Tran Date", "Chq No", "Particulars", "Amount (INR)", "Balance (INR)"],
                       ["Date", "Narration", "Chq/Ref No", "Withdrawal (Dr)/ Deposit (Cr)", "Balance"]])
    o.append("  ".join(cols))
    per = rng.randint(28, 45)
    for i, t in enumerate(doc["tx"]):
        if i and i % per == 0:
            o += [f"Page {i // per} of {(len(doc['tx']) - 1) // per + 1}", "", doc["bank"], "  ".join(cols)]
        ref = t["ref"] or "-"
        if cols[0] == "Tran Date":
            o.append("  ".join([rr.d(t["date"]), ref, t["narr"], S(t["amt"], t["dc"]), S(t["bal"], "C")]))
        else:
            o.append("  ".join([rr.d(t["date"]), t["narr"], ref, S(t["amt"], t["dc"]), S(t["bal"], "C")]))
    D, C, td, tc = _totals(doc)
    o += ["", f"TRANSACTION TOTAL{'  '}{S(td, 'D')}  {S(tc, 'C')}", f"CLOSING BALANCE  {S(doc['closing'], 'C')}",
          f"No. of debits: {len(D)}   No. of credits: {len(C)}",
          "Unless the constituent notifies the bank immediately of any discrepancy found by him in this statement of account, "
          "it will be taken that he has found the account correct."]
    return "\n".join(o)


def render_passbook(doc, rr):
    """Printed passbook: fixed-width columns, wrapped particulars, B/F and C/F per passbook page."""
    rng = rr.rng
    W = [11, rng.choice([24, 28, 32]), 10, 14, 14, 16]
    nm = rr.n
    o = [doc["bank"].center(78).rstrip(), "PASS BOOK".center(78).rstrip() if rng.random() < 0.5 else "SAVINGS BANK PASSBOOK".center(78).rstrip()]
    o += _header_kv(doc, rr, sep=" : ") + [_period_line(doc, rr), ""]
    head = ("Date".ljust(W[0]) + "Particulars".ljust(W[1]) + "Chq.No.".ljust(W[2]) + "Withdrawals".rjust(W[3]) +
            "Deposits".rjust(W[4]) + "Balance".rjust(W[5]))
    per = rng.randint(20, 30)
    bal = doc["opening"]
    for i, t in enumerate(doc["tx"]):
        if i % per == 0:
            if i:
                o += [" " * W[0] + "C/F".ljust(W[1] + W[2]) + " " * (W[3] + W[4]) + nm(bal).rjust(W[5]), "", f"-- passbook page {i // per + 1} --"]
            o += [head, "=" * len(head), " " * W[0] + ("B/F" if i else "OPENING BALANCE").ljust(W[1] + W[2]) + " " * (W[3] + W[4]) + nm(bal).rjust(W[5])]
        lines = _hard_wrap(t["narr"], W[1] - 1)
        chq = (t["ref"] if t["kind"] in ("chq", "chq_dep") else "")[:W[2] - 1]
        a = nm(t["amt"])
        o.append(rr.d(t["date"]).ljust(W[0]) + lines[0].ljust(W[1]) + chq.ljust(W[2]) + (a if t["dc"] == "D" else "").rjust(W[3]) +
                 (a if t["dc"] == "C" else "").rjust(W[4]) + nm(t["bal"]).rjust(W[5]))
        o += [" " * W[0] + x for x in lines[1:]]
        bal = t["bal"]
    D, C, td, tc = _totals(doc)
    o += ["-" * len(head), "TOTAL".ljust(W[0] + W[1] + W[2]) + nm(td).rjust(W[3]) + nm(tc).rjust(W[4]) + nm(doc["closing"]).rjust(W[5])]
    return "\n".join(o)


def _hard_wrap(text, width):
    out = []
    for ln in wrap(text, width):
        while len(ln) > width:
            out.append(ln[:width]); ln = ln[width:]
        out.append(ln)
    return out


def _kv_pairs(doc, rr):
    rng = rr.rng
    p = [["Account Name", doc["holder"]]]
    if doc["joint"]:
        p.append(["Joint Holder", doc["joint"]])
    p += [["Account Number", doc["acct"]], ["Account Type", doc["atype"]], ["Branch", doc["branch"]], ["IFSC", doc["ifsc"]]]
    if doc["micr"]:
        p.append(["MICR", doc["micr"]])
    if doc["cif"]:
        p.append([rng.choice(["Customer ID", "CIF No"]), doc["cif"]])
    p.append(["Address", f"{doc['addr']}, {doc['city']} {doc['pin']}"])
    if doc["open_date"]:
        p.append(["Account Open Date", rr.d(doc["open_date"])])
    if doc["nomination"]:
        p.append(["Nomination", doc["nomination"]] + ([doc["nominee"]] if doc["nominee"] else []))
    if rng.random() < 0.3:
        rng.shuffle(p)
    return p


def render_csv(doc, rr):
    """Net-banking CSV export: key,value header rows then a comma-separated transaction table."""
    import csv
    import io
    rng = rr.rng
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n", quoting=rng.choice([csv.QUOTE_MINIMAL, csv.QUOTE_MINIMAL, csv.QUOTE_ALL]))
    w.writerow(["Bank Name", doc["bank"]])
    for row in _kv_pairs(doc, rr):
        w.writerow(row)
    w.writerow(["Statement From", rr.d(doc["start"]), "To", rr.d(doc["end"])])
    w.writerow(["Opening Balance", rr.n(doc["opening"])])
    w.writerow([])
    cols = rng.choice([["Txn Date", "Value Date", "Description", "Ref No./Cheque No.", "Debit", "Credit", "Balance"],
                       ["Tran Date", "Particulars", "Chq/Ref Number", "Value Date", "Withdrawal Amount", "Deposit Amount", "Balance"]])
    w.writerow(cols)
    for t in doc["tx"]:
        a = rr.n(t["amt"])
        dr, cr = (a, "") if t["dc"] == "D" else ("", a)
        if cols[0] == "Txn Date":
            w.writerow([rr.d(t["date"]), rr.d(t["vdate"]), t["narr"], t["ref"], dr, cr, rr.n(t["bal"])])
        else:
            w.writerow([rr.d(t["date"]), t["narr"], t["ref"], rr.d(t["vdate"]), dr, cr, rr.n(t["bal"])])
    D, C, td, tc = _totals(doc)
    w.writerow([])
    w.writerow(["Total Debits", rr.n(td), "Total Credits", rr.n(tc)])
    w.writerow(["Closing Balance", rr.n(doc["closing"])])
    w.writerow(["*** End of Statement ***"])
    return buf.getvalue().rstrip("\n")


def _box(rows, width):
    out = ["+" + "-" * (width - 2) + "+"]
    for r in rows:
        out.append("| " + r.ljust(width - 4) + " |")
    out.append("+" + "-" * (width - 2) + "+")
    return out


def render_multipage_ocr(doc, rr):
    """Multi-page OCR: repeated page headers/footers, a Statement Summary box, page-break artifacts, split rows."""
    rng = rr.rng
    D, C, td, tc = _totals(doc)
    per = rng.randint(18, 30)
    pages = [doc["tx"][i:i + per] for i in range(0, len(doc["tx"]), per)]
    npg = len(pages)
    acct_line = f"A/c No: {doc['acct']}  {doc['holder']}"
    box = _box(["STATEMENT SUMMARY", f"Opening Balance      : {rr.n(doc['opening'])}", f"Total Debits ({len(D)})  : {rr.n(td)}",
                f"Total Credits ({len(C)}) : {rr.n(tc)}", f"Closing Balance      : {rr.n(doc['closing'])}"], rng.choice([46, 52, 60]))
    mbox = []
    if rng.random() < 0.3:
        rows = ["MONTH-WISE SUMMARY  Month | Debits | Credits"]
        for (y, m) in _months(doc):
            md = r2(sum(t["amt"] for t in D if (t["date"].year, t["date"].month) == (y, m)))
            mc = r2(sum(t["amt"] for t in C if (t["date"].year, t["date"].month) == (y, m)))
            rows.append(f"{inv.MONTHS[m - 1][:3]}-{y} | {rr.n(md)} | {rr.n(mc)}")
        mbox = _box(rows, 60)
    brk = rng.choice(["\f", "---------- page break ----------", "", "(continued on next page)", "Contd..."])
    cols = rng.choice(["Date  Particulars  Ref/Chq  Debit  Credit  Balance", "DATE PARTICULARS REF DEBIT CREDIT BALANCE",
                       "Txn Dt | Description | Ref | Withdrawal | Deposit | Balance"])
    summary_first = rng.random() < 0.5
    o = []
    for pi, pg in enumerate(pages):
        o += [f"{doc['bank']}", rng.choice([f"Page {pi + 1} of {npg}", f"Page {pi + 1}/{npg}", f"- {pi + 1} -"])]
        if pi == 0:
            o += _hdr_lines(doc, rr) + [_period_line(doc, rr)]
            if summary_first:
                o += box + mbox
        else:
            o.append(acct_line)
        o.append(cols)
        for t in pg:
            a = rr.n(t["amt"])
            cells = [rr.d(t["date"]), t["narr"], t["ref"], a if t["dc"] == "D" else "", a if t["dc"] == "C" else "", rr.n(t["bal"])]
            if rng.random() < 0.15:  # OCR splits the row after the narration
                o += [" ".join(x for x in cells[:2] if x), " ".join(x for x in cells[2:] if x)]
            else:
                o.append(" ".join(x for x in cells if x))
        o.append(rng.choice(["This is a system generated statement.", "Computer generated statement - signature not required.",
                             f"Registered Office: {doc['bank']}"]))
        if pi < npg - 1:
            o.append(brk)
    if not summary_first:
        o += box + mbox
    o.append("*** END OF STATEMENT ***")
    return "\n".join(o)


RENDER.update({"hdfc_table": (render_hdfc_table, ["dmy_slash", "d_mon_y"]),
               "icici_remarks": (render_icici_remarks, ["dmy_slash"]),
               "drcr_suffix": (render_drcr_suffix, ["dmy_dash", "dmy_slash", "dmy_dash_mon", "d_mon_y"]),
               "passbook_fixed": (render_passbook, ["dmy_dash", "dmy_slash", "dmy_dot"]),
               "csv_export": (render_csv, ["dmy_slash", "iso", "dmy_dash", "d_mon_y"]),
               "multipage_ocr": (render_multipage_ocr, ["d_mon_y", "dmy_slash", "dmy_dash_mon", "dmy_dot"])})

# ----------------------------------------------------------------- v3 computed fields
# (leaf name options, description, debit/credit side, kinds) -- the narration hint in the description matches make_txn
CAT_SUMS = [
    (["imps_debit_total", "imps_payments_total"], "Sum of all IMPS debits (narration starting IMPS/) in the period; 0 if none.", "D", {"imps_dr"}),
    (["imps_credit_total", "imps_receipts_total"], "Sum of all IMPS credits (narration starting IMPS/) in the period; 0 if none.", "C", {"imps_cr"}),
    (["neft_debit_total", "outgoing_neft_total"], "Sum of all outgoing NEFT transfers (narration starting NEFT DR) in the period; 0 if none.", "D", {"neft_dr"}),
    (["incoming_neft_total", "neft_receipts_total"], "Sum of all incoming NEFT transfers (narration starting NEFT CR) in the period; 0 if none.", "C", {"neft_cr"}),
    (["upi_credit_total", "upi_receipts_total"], "Sum of all UPI credits (narration starting UPI/) in the period; 0 if none.", "C", {"upi_cr"}),
    (["cheque_deposits_total", "cheques_deposited_total"], "Sum of cheques deposited (narration starting CLG CHQ DEP) in the period; 0 if none.", "C", {"chq_dep"}),
    (["cheque_debits_total", "cheques_paid_total"], "Sum of cheques paid out (narration starting CHQ PAID) in the period; 0 if none.", "D", {"chq"}),
    (["total_bank_charges", "all_charges_total"], "Sum of all bank charges debited in the period: SMS alert charges plus any other fee or charge rows "
     "(annual fee, NEFT charges, cash handling, minimum balance, cheque book charges); 0 if none.", "D", {"sms", "chg"}),
    (["interest_earned", "total_interest_credit"], "Total interest credited in the period (narration starting INT.PD); 0 if none.", "C", {"int"}),
    (["card_pos_spend_total", "pos_purchases_total"], "Sum of debit-card POS purchases (narration starting POS) in the period; 0 if none.", "D", {"pos"}),
    (["ach_debit_total", "auto_debits_total"], "Sum of ACH auto-debits (narration starting ACH D-) in the period; 0 if none.", "D", {"ach"}),
    (["salary_credit_total", "salary_received"], "Sum of salary credits (narration starting SALARY CREDIT) in the period; 0 if none.", "C", {"salary"}),
    (["atm_cash_withdrawn", "cash_withdrawn_at_atm"], "Total cash withdrawn at ATMs (narration starting ATM WDL) in the period; 0 if none.", "D", {"atm"}),
]
CAT_COUNTS = [
    (["imps_transaction_count", "number_of_imps_transactions"], "Number of IMPS transactions, debits and credits (narration starting IMPS/).", None, {"imps_dr", "imps_cr"}),
    (["upi_credit_count", "number_of_upi_credits"], "Number of UPI credits (narration starting UPI/).", "C", {"upi_cr"}),
    (["cheque_transaction_count", "number_of_cheque_transactions"], "Number of cheque transactions, paid or deposited (narration starting CHQ PAID or CLG CHQ DEP).", None, {"chq", "chq_dep"}),
    (["charge_debit_count", "number_of_charge_entries"], "Number of bank charge debits (SMS alert charges plus any other fee or charge rows).", "D", {"sms", "chg"}),
    (["neft_transaction_count", "number_of_neft_transfers"], "Number of NEFT transfers in or out (narration starting NEFT CR or NEFT DR).", None, {"neft_cr", "neft_dr"}),
    (["pos_transaction_count", "number_of_card_purchases"], "Number of debit-card POS purchases (narration starting POS).", "D", {"pos"}),
]


def _cents(x):
    return int(round(x * 100))


def computed_fields_v3(doc, rng):
    T = doc["tx"]
    D = [t for t in T if t["dc"] == "D"]
    C = [t for t in T if t["dc"] == "C"]
    out = []
    a = out.append
    for names, desc, side, kinds in rng.sample(CAT_SUMS, 4):
        a(Field(("computed", rng.choice(names)), "number", desc + NUM,
                r2(sum(t["amt"] for t in T if t["kind"] in kinds and (side is None or t["dc"] == side)))))
    for names, desc, side, kinds in rng.sample(CAT_COUNTS, 2):
        a(Field(("computed", rng.choice(names)), "integer", desc + INT,
                sum(1 for t in T if t["kind"] in kinds and (side is None or t["dc"] == side))))
    # threshold counts (dropped when some amount sits exactly on the threshold)
    for _ in range(2):
        side = rng.choice(["D", "C", "U"])
        S = {"D": D, "C": C, "U": [t for t in D if t["kind"] == "upi_dr"]}[side]
        noun = {"D": "debits", "C": "credits", "U": "UPI debits"}[side]
        key = {"D": "debits", "C": "credits", "U": "upi_debits"}[side]
        thr = rng.choice([200, 500, 1000, 2000] if side == "U" else [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000])
        if not S or any(t["amt"] == thr for t in S):
            continue
        tk = f"{thr // 1000}k" if thr >= 1000 else str(thr)
        if rng.random() < 0.5:
            a(Field(("computed", f"{key}_below_{tk}"), "integer", f"Number of {noun} of less than {thr_txt(thr)}." + INT,
                    sum(1 for t in S if t["amt"] < thr)))
        else:
            a(Field(("computed", f"{key}_above_{tk}"), "integer", f"Number of {noun} of more than {thr_txt(thr)}." + INT,
                    sum(1 for t in S if t["amt"] > thr)))
    # extremes (dropped on ties)
    for S, noun, k in [(D, "debit", "debit"), (C, "credit", "credit")]:
        if not S:
            continue
        for which, fn in [("largest", max), ("smallest", min)]:
            v = fn(t["amt"] for t in S)
            hits = [t for t in S if t["amt"] == v]
            if len(hits) != 1:
                continue
            if not (which == "largest" and noun == "credit"):  # largest credit already exists in the v1 set
                a(Field(("computed", rng.choice([f"{which}_{k}_amount", f"{which}_single_{k}"])), "number",
                        f"Amount of the single {which} {noun}." + NUM, v))
            if not (which == "largest"):  # date of largest debit/credit already exist
                a(Field(("computed", rng.choice([f"date_of_{which}_{k}", f"{which}_{k}_date"])), "string",
                        f"Date of the single {which} {noun}, ISO 8601 (YYYY-MM-DD).", hits[0]["date"].isoformat()))
    # days with negative net flow
    net = {}
    for t in T:
        net[t["date"]] = net.get(t["date"], 0) + (_cents(t["amt"]) if t["dc"] == "C" else -_cents(t["amt"]))
    a(Field(("computed", rng.choice(["negative_net_flow_days", "days_with_net_outflow"])), "integer",
            "Number of dates on which total debits exceeded total credits (count only dates that have transactions)." + INT,
            sum(1 for v in net.values() if v < 0)))
    # month-end balances
    months = _months(doc)
    bal, ends = _cents(doc["opening"]), []
    for ym in months:
        for t in T:
            if (t["date"].year, t["date"].month) == ym:
                bal = _cents(t["bal"])
        ends.append(bal)
    q, r = divmod(sum(ends), len(ends))
    if 2 * r != len(ends):  # exact half-paisa ties dropped
        a(Field(("computed", rng.choice(["average_monthly_closing_balance", "avg_month_end_balance"])), "number",
                "Average of the month-end balances over the calendar months in the period (balance after the last transaction "
                "of each month, carried forward from the previous month if a month has none), rounded to 2 decimals." + NUM,
                (q + (1 if 2 * r > len(ends) else 0)) / 100))
    if len(months) > 1:
        md = {ym: sum(_cents(t["amt"]) for t in D if (t["date"].year, t["date"].month) == ym) for ym in months}
        top = max(md.values())
        if sum(1 for v in md.values() if v == top) == 1:
            ym = [k for k, v in md.items() if v == top][0]
            a(Field(("computed", rng.choice(["month_with_highest_debits", "peak_spending_month"])), "string",
                    "Calendar month with the highest total debits, as YYYY-MM.", f"{ym[0]:04d}-{ym[1]:02d}"))
        mc = {ym: sum(_cents(t["amt"]) for t in C if (t["date"].year, t["date"].month) == ym) for ym in months}
        top = max(mc.values())
        if sum(1 for v in mc.values() if v == top) == 1:
            ym = [k for k, v in mc.items() if v == top][0]
            a(Field(("computed", rng.choice(["month_with_highest_credits", "peak_inflow_month"])), "string",
                    "Calendar month with the highest total credits, as YYYY-MM.", f"{ym[0]:04d}-{ym[1]:02d}"))
    # balance at end of a given day
    day = doc["start"] + dt.timedelta(days=rng.randint(0, (doc["end"] - doc["start"]).days))
    b = doc["opening"]
    for t in T:
        if t["date"] <= day:
            b = t["bal"]
    a(Field(("computed", rng.choice(["balance_on_date", "balance_as_of_date"])), "number",
            f"Account balance at the end of {day.day} {inv.MONTHS[day.month - 1]} {day.year} (after all transactions dated that day)." + NUM, b))
    return out


def select_fields_v3(doc, rng):
    out, n_comp = select_fields(doc, rng)
    new = computed_fields_v3(doc, rng)
    seen, uniq = set(), []
    for f in new:
        if f.path[-1] not in seen:
            seen.add(f.path[-1]); uniq.append(f)
    old_comp = [f for f in out if f.path[0] == "computed"]
    k = min(len(uniq), rng.randint(3, 6))
    drop = {id(f) for f in rng.sample(old_comp, min(len(old_comp), max(0, k - 2)))}
    keep_names = {f.path[-1] for f in out if id(f) not in drop}
    add = [f for f in rng.sample(uniq, k) if f.path[-1] not in keep_names]
    res = [f for f in out if id(f) not in drop] + add
    if rng.random() < 0.7:
        res = [f for f in res if f.path[0] != "computed"] + [f for f in res if f.path[0] == "computed"]
    else:
        rng.shuffle(res)
    return res, sum(1 for f in res if f.path[0] == "computed")


def gen_one_v3(rid, rng, layout, name):
    doc = make_doc(rng, v3=True)
    fields, n_comp = select_fields_v3(doc, rng)
    fn, ds = RENDER[layout]
    rr = R(rng, ds)
    ctx = fn(doc, rr)
    scanned = rng.random() < 0.3 and layout in ("hdfc_table", "drcr_suffix", "passbook_fixed", "multipage_ocr")
    if scanned:
        prot = [f.value for f in fields if isinstance(f.value, str)] + [doc["holder"], doc["bank"]]
        ctx = ocr_noise(ctx, rng, protect=prot)
    tags = {"src": name, "family": "statement", "layout": layout, "schema_cx": "hard" if n_comp >= 5 else "medium",
            "modality": "image", "scanned": scanned}
    return build_record(rid, ctx, rng.choice(STMT_QUESTIONS), fields, tags, rng, OBJ_DESC, ENUMS, {})


if __name__ == "__main__":
    inv.main(gen=gen_one, train_layouts=TRAIN_LAYOUTS, dev_layout=DEV_LAYOUT, family="statement")
