"""Synthetic phone-call transcripts (layouts order_call / support_call) for structured extraction.

A call is generated from an explicit event list (items added, quantity corrected, item dropped, discount agreed,
delivery/resolution date moved, order/invoice number misread and corrected ...). GT = final state, computed in code.

Transcript styles (train): spk_ts   "[m:ss] SPEAKER_00: ..."  (practice-like, optional ASR boundary noise)
                           role     "Agent: ... / Customer: ..."  (no timestamps)
                           hms_named "[00:01:23] Priya (Agent): ..."
                    v3:    ivr_transfer, asr_diar, callback_note, two_call (see V3_STYLES)
Held-out style (dev only): outbound  supplier calls the customer back; "(mm:ss) Speaker 1: ..." labels.

  python generators/docs_call.py --kind mix --n 2500 --seed 1 --out call_v1 --split train
  python generators/docs_call.py --kind mix --n 150 --seed 9001 --out call_dev --split dev
"""
import argparse, json, random, re, sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "generators"))
from common.docgen import Field, make_record, MONTHS  # noqa: E402
from docs_email import FIRST, LAST, CO_STEMS, CO_SECT, CO_SUFFIX_BUY, CO_SUFFIX_SUP, CITIES, ITEMS, num  # noqa: E402

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
        "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " and " + words(n % 100))
    if n < 100000:
        return words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + words(n % 1000))
    return str(n)


def ordinal(d):
    return f"{d}{'th' if 11 <= d % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(d % 10, 'th')}"


def spoken_date(d, rng):
    m = MONTHS[d.month - 1]
    return rng.choice([f"{ordinal(d.day)} {m} {d.year}", f"{d.day} {m} {d.year}", f"{ordinal(d.day)} of {m} {d.year}",
                       f"{m} {ordinal(d.day)}, {d.year}"])


def spoken_qty(q, rng):
    if q == 12 and rng.random() < 0.3:
        return "one dozen"
    if q == 24 and rng.random() < 0.2:
        return "two dozen"
    if q <= 100 and rng.random() < 0.35:
        return words(q)
    return str(q)


def indgroup(n):
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
    return f"{head},{tail}"


def money(x, rng):
    x = num(x)
    if isinstance(x, float):
        s = f"{x:,.2f}"
        return rng.choice([f"Rs. {s}", f"{s} rupees", f"rupees {s}"])
    s = rng.choice([indgroup(x), f"{x:,}", str(x)])
    return rng.choice([f"Rs. {s}", f"{s} rupees", f"Rs {s}", f"rupees {s}"])


def rel_days(n, rng):
    if n % 7 == 0 and rng.random() < 0.6:
        w = n // 7
        return f"{words(w) if rng.random() < 0.7 else w} week{'s' if w > 1 else ''} from today"
    return f"{n if rng.random() < 0.6 else words(n)} days from today"


UNIT_SPOKEN = {"Nos": "piece", "Hrs": "hour", "Kg": "kg", "Ltr": "litre", "Box": "box", "Bag": "bag", "Mtr": "meter",
               "Set": "set", "Month": "month", "Job": "job", "Tin": "tin", "Ream": "ream", "Pad": "pad", "Can": "can",
               "Roll": "roll", "Bucket": "bucket", "Pkt": "packet", "Sheet": "sheet"}


def plural(u, q):
    if q == 1:
        return u
    return {"box": "boxes", "kg": "kilograms", "litre": "litres", "month": "months"}.get(u, u + "s")


def short_desc(d, rng):
    s = re.sub(r"\(.*?\)", "", d)
    s = " ".join(w for w in s.split() if not re.search(r"\d", w) and w.lower() not in ("x", "-", "per", "incl."))
    s = re.sub(r"\s+", " ", s).strip(" -&")
    return s.lower() if rng.random() < 0.6 else s


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


# ----------------------------------------------------------------------------------------------- common call scaffold
class Call:
    def __init__(self, rng, style, kind):
        r = self.rng = rng
        self.style, self.kind = style, kind
        self.agent = r.choice(FIRST)
        self.cust = person(r)
        self.sup = f"{r.choice(CO_STEMS)} {r.choice(CO_SECT)} {r.choice(CO_SUFFIX_SUP)}"
        self.cco = None if r.random() < 0.15 else f"{r.choice(CO_STEMS)} {r.choice(CO_SECT)} {r.choice(CO_SUFFIX_BUY)}"
        self.call_date = date(2026, 1, 5) + timedelta(days=r.randint(0, 330))
        self.date_stated = r.random() < 0.9
        self.u = []  # (role, text) role in {"A","C"}
        self.hon = r.choice(["sir", "ma'am", "sir", "ji"])
        self.log = []  # change log for the independent self-check replay (never consumes rng)

    def hook(self, name):
        """extension point for the v3 styles (no-op for the original styles)."""
        return None

    def A(self, t):
        self.u.append(("A", t))

    def C(self, t):
        self.u.append(("C", t))

    def opening(self):
        r = self.rng
        dept = " Customer Support" if self.kind == "support" and r.random() < 0.6 else ""
        if self.style == "outbound":
            self.C("Hello?")
            self.A(f"Hello, am I speaking with {self.cust.split()[0]}? This is {self.agent} calling from {self.sup}{dept}. "
                   + ("You had left a message asking us to call back about an order." if self.kind == "order" else "You had left a message about a problem with one of our invoices."))
            self.C(f"Yes, yes, {self.cust} here" + (f" from {self.cco}." if self.cco else ".") + " Thanks for calling back.")
        else:
            g = r.choice(["Good morning", "Good afternoon", "Good morning", "Hello"])
            self.A(r.choice([f"{g}, {self.sup}{dept}, {self.agent} speaking.",
                             f"{g}. Thank you for calling {self.sup}{dept}. This is {self.agent} speaking. How can I help you today?",
                             f"{g}, {self.sup}{dept}. This is {self.agent} speaking. How may I help you?"]))
            if self.cco:
                self.C(r.choice([f"Hi {self.agent}, good morning. This is {self.cust} calling from {self.cco}.",
                                 f"Han, {g.lower()} {self.agent}, {self.cust} here, from {self.cco}.",
                                 f"{g}, {self.agent}. My name is {self.cust}, from {self.cco}."]))
            else:
                self.C(f"{g}, {self.agent}. My name is {self.cust}.")
        smalls = [
            [("A", "How are you? Busy day?"), ("C", "Very busy, don't ask. Month end, the whole team is running around."),
             ("A", "Ha, tell me about it. The system is also slow this morning."), ("C", "Same here. Anyway, let's get this done quickly.")],
            [("A", f"Oh, hello {self.hon}, good to hear from you again. How is everything at your end?"),
             ("C", "All good, all good. Festival season, so lots of running around, uh, you know how it is."),
             ("A", "Yes, yes, same here. Our warehouse people are working Sundays also."), ("C", "Ha, okay. So, uh, let me tell you why I called.")],
            [("A", "Sorry, the line is a little unclear. Can you hear me okay?"), ("C", "Yes, yes, now it's better. I'm travelling, so the network is, uh, a bit patchy."),
             ("A", "No problem, I'll repeat things if needed."), ("C", "Okay, thanks.")],
        ]
        sm = r.choice(smalls)
        k = r.choice([0, 2, 2, 4, 4])
        for role, t in sm[:k]:
            self.u.append((role, t))

    def today_line(self):
        r = self.rng
        if not self.date_stated:
            return r.choice(["Let me open a new form.", "One second, opening the screen."])
        sd = spoken_date(self.call_date, r)
        return r.choice([f"Let me open a new order. Today is {sd}, so the system will take that date.",
                         f"Just for my records, today is {sd}.", f"Today is {sd} and I'll log the call against that.",
                         f"Okay, so today being {sd}, I'm creating the entry now."])

    def ask_email(self):
        r = self.rng
        if r.random() < 0.4:
            self.A(r.choice(["Just give me one minute, I'm saving this in the system. It's a bit slow today.", "One moment please, the screen is loading."]))
            self.C(r.choice(["Sure, take your time. Meanwhile, uh, can you also tell me if the last payment was received?", "No problem, I'll hold."]))
            self.A(r.choice(["Yes, I can see the last payment is updated, nothing pending from your side. Okay, it's saved now.", "Thanks for holding. It's saved now."]))
        self.email = None
        if r.random() < 0.3:
            f, l = self.cust.lower().split(" ", 1)
            dom = (self.cco.split()[0].lower() + r.choice([".in", ".com", ".co.in"])) if self.cco else r.choice(["gmail.com", "yahoo.co.in", "rediffmail.com"])
            self.email = f"{f}.{l.replace(' ', '').replace(chr(39), '')}@{dom}"
            self.A("Can I have an email ID for the confirmation?")
            self.C(f"Yes, it's {self.email}.")
            self.A(f"{self.email}, noted.")
        elif r.random() < 0.3:
            self.A("Shall I send the confirmation to the email we have on file?")
            self.C("Yes, same one.")

    def closing(self):
        r = self.rng
        self.A(r.choice(["Anything else today?", f"Is there anything else I can help you with, {self.hon}?"]))
        self.C(r.choice(["No, that's all. Bye.", "No, that's everything. You've been very helpful.", "Nothing else. Thank you, bye."]))
        wrong = r.choice(FIRST) if r.random() < 0.15 else self.agent
        if wrong != self.agent:
            self.C(f"Thanks, {wrong}.")
        self.A(r.choice([f"Thank you for calling {self.sup}. Have a good day.", "Thank you, have a nice day. Bye.",
                         f"My pleasure. Have a good day, {self.hon}."]))

    # ------------------------------------------------------------------ rendering
    def render(self):
        r = self.rng
        utts = []
        fill = r.choice([0.0, 0.1, 0.2, 0.3])
        for role, text in self.u:
            if r.random() < fill:
                w0 = text.split(" ", 1)[0].strip(",.?!")
                low = w0 in ("Yes", "No", "Okay", "Sure", "That", "The", "Let", "Just", "First", "Next", "Then", "And", "Wait",
                             "Sorry", "Good", "Hello", "Now", "One", "Done", "Got", "It", "Thanks", "Thank", "We", "Your", "Can", "How")
                text = r.choice(["Uh, ", "Umm, ", "Okay, ", "Yeah, ", "Haan, ", "Right, ", "So, "]) + (text[:1].lower() + text[1:] if low else text)
            text = text.replace("..", ".").replace(". .", ".")
            if utts and utts[-1][0] == role and self.rng.random() < 0.85:
                utts[-1] = (role, utts[-1][1] + " " + text)
            else:
                utts.append((role, text))
        if self.style in ("spk_ts", "outbound") and r.random() < 0.3:
            utts = self.asr_noise(utts)
        lines, t = [], 0.0
        for role, text in utts:
            ts = int(t)
            if self.style == "spk_ts":
                lab = "SPEAKER_00" if role == "A" else "SPEAKER_01"
                lines.append(f"[{ts // 60}:{ts % 60:02d}] {lab}: {text}")
            elif self.style == "role":
                lab = "Agent" if role == "A" else "Customer"
                lines.append(f"{lab}: {text}")
            elif self.style == "hms_named":
                lab = f"{self.agent} (Agent)" if role == "A" else f"{self.cust.split()[0]} (Customer)"
                lines.append(f"[{ts // 3600:02d}:{ts // 60 % 60:02d}:{ts % 60:02d}] {lab}: {text}")
            else:  # outbound held-out: caller (agent) is Speaker 1? customer answers first -> Speaker 1 = customer
                lab = "Speaker 1" if role == "C" else "Speaker 2"
                lines.append(f"({ts // 60:02d}:{ts % 60:02d}) {lab}: {text}")
            t += max(1.5, len(text) / 15.0) + r.uniform(0.2, 1.5)
        sep = "\n\n" if self.style == "role" and r.random() < 0.5 else "\n"
        return sep.join(lines)

    def asr_noise(self, utts):
        r = self.rng
        out = [list(x) for x in utts]
        for i in range(len(out) - 1):
            if r.random() < 0.12:
                w = out[i][1].split()
                k = r.randint(1, 3)
                if len(w) > k + 3:
                    out[i][1] = " ".join(w[:-k])
                    out[i + 1][1] = " ".join(w[-k:]) + " " + out[i + 1][1]
            if r.random() < 0.08:
                out[i][1] = re.sub(r"[,.?!](?=\s)", "", out[i][1])
        return [tuple(x) for x in out]


# ----------------------------------------------------------------------------------------------- order call
class OrderCall(Call):
    def build(self):
        r = self.rng
        self.opening()
        self.hook("opened")
        self.C(r.choice(["Listen, I need to place an order quickly.", "I'd like to place an order, please.",
                         "I want to place an order, I'll give you the items one by one."]))
        self.A(r.choice(["Sure, sure. One second.", "Of course. Happy to help."]) + " " + self.today_line()
               + ("" if self.cco else " Is this a personal order or for a company?"))
        if not self.cco:
            self.C("Just put it under my name, that's fine.")
        n = r.randint(3, 6)
        picks = r.sample([x for x in ITEMS], n)
        self.items = []
        for i, (d, u, lo, hi) in enumerate(picks):
            us = UNIT_SPOKEN.get(u, "piece")
            p = float(round(r.uniform(lo, hi)))
            q = r.choice([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50, 60, 75, 100])
            if hi > 50000:
                q = r.choice([1, 2, 3, 4, 5])
            it = dict(desc=short_desc(d, r), unit=us, price=p, qp=p, qty=q, dropped=False, q0=q, i=i)
            self.items.append(it)
            first = "First" if i == 0 else r.choice(["Next", "Then", "Next item", "And"])
            if r.random() < 0.5:
                self.C(f"{first}, {it['desc']}. What's the price on that?")
                self.A(f"The {it['desc']} is {money(p, r)} per {us}. How many would you like?")
                self.C(f"{spoken_qty(q, r).capitalize()} {plural(us, q)}.")
            else:
                self.C(f"{first} is the {it['desc']}.")
                self.A(f"{it['desc'].capitalize()}, yes. That's {money(p, r)} per {us}. How many?")
                self.C(f"{spoken_qty(q, r).capitalize()} {plural(us, q)}.")
            ev = r.random()
            if ev < 0.15:  # immediate correction
                nq = max(1, q + r.choice([-1, 1]) * max(1, q // r.choice([2, 4, 5])))
                if nq == q:
                    nq = q + 2
                self.C(f"Wait, wait, sorry. Make that {spoken_qty(nq, r)} {plural(us, nq)}, not {q}.")
                self.A(f"No problem, so from {q} {plural(us, q)} to {nq}. Changed.")
                it["qty"] = nq
                self.log.append(("qty", i, nq))
            elif ev < 0.33:  # discount ask
                self.C(r.choice(["Hmm. Is there any room on that rate?", "That's a bit high. Can you do something on the price?"]))
                if r.random() < 0.75:
                    np_ = float(round(p * (1 - r.uniform(0.03, 0.12))))
                    if np_ >= p:
                        np_ = p - 1
                    self.A(f"Let me just check with my senior. One moment, please. Okay, {self.hon}, for this quantity we can bring it down from {money(p, r)} to {money(np_, r)} per {us}.")
                    self.C("That's much better, thank you. Go ahead with that.")
                    it["price"] = np_
                    self.log.append(("price", i, np_))
                else:
                    self.A(f"Sorry, {self.hon}, that is already our best rate. I can't go below {money(p, r)}.")
                    self.C("Okay, fine, keep it.")
            else:
                self.A(r.choice(["Okay, noted. Next?", "Done. Anything else?", "Got it."]))
        # later changes
        for _ in range(r.choice([0, 1, 1, 2])):
            live = [it for it in self.items if not it["dropped"]]
            it = r.choice(live)
            if r.random() < 0.4 and len(live) > 2:
                it["dropped"] = True
                self.log.append(("drop", it["i"]))
                self.C(f"Oh, sorry, one more change. Actually remove the {it['desc']} completely. We still have stock.")
                self.A(f"No problem, I've removed the {it['desc']} from the order.")
            else:
                old = it["qty"]
                nq = old * 2 if r.random() < 0.5 else max(1, old - max(1, old // 3))
                if nq == old:
                    nq = old + 1
                self.C(f"One more change. The {it['desc']}. Can you {'increase' if nq > old else 'reduce'} it from {old} {plural(it['unit'], old)} to {spoken_qty(nq, r)} {plural(it['unit'], nq)}?")
                self.A(f"Sure, I've updated the {it['desc']}. Right, {nq} {plural(it['unit'], nq)}.")
                it["qty"] = nq
                self.log.append(("qty", it["i"], nq))
        self.hook("items_done")
        # delivery
        self.city = r.choice(CITIES)
        self.A("Now, where should we deliver?")
        self.C(r.choice([f"Delivery to {self.city}, the new site.", f"To {self.city}.", f"{self.city}, our main godown."]))
        lead = r.choice([7, 10, 12, 14, 15, 18, 20, 21, 25, 28, 30])
        self.req = None
        mode = r.random()
        if mode < 0.6:
            self.A(self.rng.choice(["And when do you need it?", "Okay. And by when?", "Noted. When do you need delivery?"]))
        if mode < 0.35:  # customer asks a date that cannot be met
            req = self.call_date + timedelta(days=r.randint(4, max(5, lead - 3)))
            self.C(f"By {spoken_date(req, r)}. Latest.")
            self.A(f"{self.hon.capitalize()}, honestly, that's tough. Stock is coming from the factory and the route is backed up. I can't commit to that date.")
            self.C("Come on, what's the best you can do?")
            if self.date_stated and r.random() < 0.6:
                self.A(f"Realistically, {rel_days(lead, r)}. That I can promise.")
            else:
                self.A(f"Realistically, {spoken_date(self.call_date + timedelta(days=lead), r)}. That I can promise.")
            self.C("Hmm, fine, okay. But please don't slip on that.")
            self.req = req
        elif mode < 0.6:  # customer asks, agent accepts
            self.C(f"We need it by {spoken_date(self.call_date + timedelta(days=lead), r)}.")
            self.A("That should be fine, we have stock. Confirmed.")
        else:
            if self.date_stated and r.random() < 0.6:
                self.A(f"{self.city}, okay. We can deliver {rel_days(lead, r)}. Does that work for you?")
            else:
                self.A(f"{self.city}, okay. We can deliver on {spoken_date(self.call_date + timedelta(days=lead), r)}. Does that work?")
            self.C("Yes, that's fine.")
        self.deliv = self.call_date + timedelta(days=lead)
        self.log.append(("deliv", self.deliv))
        # payment
        self.adv = r.choice([None, None, 10, 20, 25, 30])
        if self.adv:
            self.A(f"And for an order this size we will need {self.adv}% advance, {self.hon}.")
            self.C("Yes, yes, I know. Accounts will send it.")
        else:
            self.A("How would you like to pay?")
            self.C(r.choice(["Cash on delivery, please.", "Same as before, 30 days credit.", "Bank transfer after delivery."]))
        # order id
        oid = str(r.randint(10000, 99999))
        if r.random() < 0.4:
            wrong = list(oid)
            i = r.randint(0, 3)
            wrong[i], wrong[i + 1] = wrong[i + 1], wrong[i]
            wrong = "".join(wrong)
            if wrong == oid:
                wrong = oid[:-1] + str((int(oid[-1]) + 1) % 10)
            self.A(f"Let me give you the order number. It's {int(wrong):,}, that is {wrong}.")
            self.C(f"{wrong}, okay.")
            self.A(f"Sorry, sorry, {self.hon}. I read it wrong, the screen is tiny. It's not {wrong}. It's {oid}. {' '.join(oid) if r.random() < 0.5 else oid}.")
            self.C("Good you caught that. Okay, got it.")
        else:
            self.A(f"Your order number is {int(oid):,}, that is {oid}.")
            self.C("Just a second, let me write that down. Okay, got it.")
        self.oid = oid
        self.ask_email()
        self.closing()
        return True

    def compute(self):
        live = [it for it in self.items if not it["dropped"]]
        total = num(sum(it["qty"] * it["price"] for it in live))
        c = {"n_items": len(live), "units": num(sum(it["qty"] for it in live)),
             "disc": num(sum((it["qp"] - it["price"]) * it["qty"] for it in live)),
             "adv_inr": num(total * self.adv / 100) if self.adv else None,
             "days": (self.deliv - self.call_date).days if self.date_stated else None}
        return c, total

    def fields(self, rng):
        c, total = self.compute()
        facts = {"order_id": self.oid, "city": self.city, "call_date": self.call_date.isoformat() if self.date_stated else None,
                 "deliv": self.deliv.isoformat(), "req": self.req.isoformat() if self.req else None, "total": total,
                 "adv": self.adv, "rep": self.agent, "supplier": self.sup, "company": self.cco, "email": self.email}
        return facts, c


OD = {
    "order_id": ("Order number the agent gave, digits only.", "string", ["order_id", "order_number"]),
    "city": ("City the goods are to be delivered to.", "string", ["ship_to_city", "delivery_city"]),
    "call_date": ("Date of the call, ISO 8601 (YYYY-MM-DD).", "string", ["call_date", "date_of_call"]),
    "deliv": ("Delivery date finally agreed, ISO 8601 (YYYY-MM-DD).", "string", ["delivery_date", "agreed_delivery_date"]),
    "req": ("The date the customer first asked for, only if it could not be met; ISO 8601 (YYYY-MM-DD).", "string", ["requested_delivery_date"]),
    "total": ("Value of the final order in INR: sum of final quantity x final unit price over items not dropped. Give a JSON number without currency symbols, units or thousands separators.", "number", ["order_total", "order_value_inr"]),
    "adv": ("Advance payment as a percentage (e.g. 20 for 20%). Give a JSON number without currency symbols, units or thousands separators.", "number", ["advance_payment_percent", "advance_percent"]),
    "rep": ("First name of the supplier's agent.", "string", ["representative", "agent_name"]),
    "supplier": ("The supplier company that answered the call.", "string", ["supplier"]),
    "company": ("Customer's company name exactly as said.", "string", ["company", "customer_company"]),
    "email": ("Customer's email address, if given.", "string", ["customer_email", "contact_email"]),
    "n_items": ("Number of items in the final order (after any dropped). Give a JSON integer.", "integer", ["items_ordered", "final_item_count"]),
    "units": ("Sum of the final quantities of the items ordered. Give a JSON number without currency symbols, units or thousands separators.", "number", ["total_units", "total_quantity"]),
    "disc": ("Saving from discounts agreed on the call: (quoted price - final price) x final quantity, summed; 0 if none. Give a JSON number without currency symbols, units or thousands separators.", "number", ["discount_saving", "saving_from_discount"]),
    "adv_inr": ("Advance payable in INR: the advance percentage of the order value. Give a JSON number without currency symbols, units or thousands separators.", "number", ["advance_inr", "advance_amount"]),
    "days": ("Days from the call date to the agreed delivery date. Give a JSON integer.", "integer", ["days_until_delivery", "lead_time_days"]),
}


# ----------------------------------------------------------------------------------------------- support call
COMPLAINTS = {
    "Short delivery": ("Short delivery. We've been billed for the full order, but a few items never reached us.", "Which items?"),
    "Duplicate charge": ("It's a duplicate charge. Some of the lines have been billed twice.", "Okay, a duplicate charge. Which items exactly?"),
    "Wrong item delivered": ("Wrong items were delivered. What came is not what we ordered.", "Sorry about that. Which items were wrong?"),
    "Damaged goods": ("Some of the goods arrived damaged. The cartons were crushed.", "Oh, I'm sorry. Which items were damaged?"),
    "Rate mismatch": ("The rates billed don't match the agreed rates. We've been overcharged.", "Okay, a rate mismatch. Which lines?"),
    "Quality issue": ("There's a quality problem with some of the material. It's not as per spec.", "Understood. Which items have the quality issue?"),
}


class SupportCall(Call):
    def build(self):
        r = self.rng
        self.opening()
        self.hook("opened")
        self.C(r.choice(["I'm calling about an invoice. There's a problem with it.", "I've got a problem with one of your invoices."]))
        self.A(r.choice(["Sure, let me pull it up.", "Sure, let's sort it out."]) + " " + self.today_line() + " Could I have your customer ID, please?")
        self.cid = str(r.randint(100000, 999999))
        if r.random() < 0.15:
            bad = self.cid[:3] + self.cid[4] + self.cid[3] + self.cid[5:]
            if bad == self.cid:
                bad = self.cid[:-1] + str((int(self.cid[-1]) + 3) % 10)
            self.C(f"Yes, it's {bad}.")
            self.A(f"{indgroup(int(bad))}. Hmm, that's not showing anything.")
            self.C(f"Sorry, sorry, I read the wrong line. It's {self.cid}.")
        else:
            self.C(f"Yes, it's {self.cid}.")
        nm = f"Okay, {self.cco}," if self.cco else f"Okay, {self.cust.split()[-1]},"
        self.A(f"{indgroup(int(self.cid))}. Got it. {nm} I've got your account. Which invoice is it?")
        self.inv = str(r.randint(10000, 99999))
        self.bill_date = self.call_date - timedelta(days=r.randint(3, 45))
        self.bill = float(r.choice(range(8000, 200000, 250)))
        if r.random() < 0.3:
            bad = self.inv[1] + self.inv[0] + self.inv[2:]
            if bad == self.inv:
                bad = str(int(self.inv) + 9)[:5]
            self.C(f"Invoice number is {bad}.")
            self.A(f"{indgroup(int(bad))}. Hmm, {self.hon}, that one isn't showing under your account. Could you check once?")
            self.C(f"Wait, let me look. Sorry, I swapped the digits. It's {self.inv}.")
        else:
            self.C(f"Invoice number {self.inv}.")
        if r.random() < 0.5:
            self.A(f"{indgroup(int(self.inv))}, yes, here it is. Invoice dated {spoken_date(self.bill_date, r)}. Billed amount {money(self.bill, r)}. Is that the one?")
            self.C("That's the one.")
        else:
            self.A(f"{indgroup(int(self.inv))}, dated {spoken_date(self.bill_date, r)}. Is that the one?")
            self.C(f"That's it. Billed amount is {money(self.bill, r)}.")
        self.ctype = r.choice(list(COMPLAINTS))
        say, ask = COMPLAINTS[self.ctype]
        self.A("What's the issue with it?")
        self.C(say)
        self.A(ask)
        n = r.randint(2, 5)
        self.items = []
        for i, (d, u, lo, hi) in enumerate(r.sample(ITEMS, n)):
            us = UNIT_SPOKEN.get(u, "piece")
            q = r.choice([2, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50, 60, 100])
            it = dict(desc=short_desc(d, r), unit=us, qty=q, withdrawn=False, q0=q, i=i)
            self.items.append(it)
            lead = "First" if i == 0 else r.choice(["Then", "Next", "And"])
            self.C(r.choice([f"{lead}, {spoken_qty(q, r)} {plural(us, q)} of {it['desc']}.", f"{lead}, the {it['desc']}, {spoken_qty(q, r)} {plural(us, q)}."]))
            if r.random() < 0.12:
                nq = max(1, q - max(1, q // 4))
                self.C(f"Sorry, not {q}, it's {spoken_qty(nq, r)} {plural(us, nq)} of that.")
                it["qty"] = nq
                self.log.append(("qty", i, nq))
            self.A(r.choice(["Okay, noted.", "Got it. Next?", "Mm-hmm.", f"{it['desc'].capitalize()}, yes. Noted."]))
        if r.random() < 0.45 and n >= 3:
            it = r.choice(self.items)
            it["withdrawn"] = True
            self.log.append(("withdraw", it["i"]))
            self.A(f"Just a second, I'm checking the dispatch record. For the {it['desc']}, the system shows it was sent as a separate consignment. Did your store maybe receive it?")
            self.C(f"Hang on, let me ask. ... Oh, okay. Sorry, {self.agent}, it came yesterday evening. Please take the {it['desc']} out of the complaint.")
            self.A(f"No problem. So we drop the {it['desc']} from the complaint.")
        self.hook("items_done")
        live = [it for it in self.items if not it["withdrawn"]]
        self.A(f"Done. So it's {len(live) if r.random() < 0.5 else words(len(live))} items." if r.random() < 0.5 else "Done, I've updated the list.")
        # refund
        mode = r.random()
        if mode < 0.15:
            self.refund, self.rmode = None, "Replacement"
            self.C("I don't want money back. Just send the correct material.")
            self.A("Okay, we'll arrange a replacement at no cost. I'll mark it as replacement.")
        else:
            pct = r.choice([10, 12.5, 15, 20, 25, 30, 40, 50, 100, None])
            self.refund = num(self.bill * pct / 100) if pct else float(r.randint(5, 60) * 250)
            if self.refund >= self.bill:
                self.refund = num(self.bill)
            self.refund = num(self.refund)
            self.rmode = r.choice(["Credit note", "Bank transfer", "Credit note", "UPI transfer"])
            self.C("I just want the money adjusted. No redelivery.")
            if r.random() < 0.3:
                first = num(self.refund * 1.1)
                self.A(f"Let me calculate that. One moment. For those items it comes to {money(first, r)}. Sorry, sorry, I added the GST twice. It's {money(self.refund, r)}.")
            else:
                self.A(f"Let me calculate that. One moment. For those items it comes to {money(self.refund, r)}.")
            self.C("Yes, that matches what our accounts worked out. Fine.")
            if self.rmode == "Credit note":
                self.A("The refund will be given as a credit note, which you can adjust against your next order. Is that okay?")
                self.C("Credit note is fine. We order every month anyway.")
            else:
                self.A("How would you like the refund? We can do a credit note or a bank transfer.")
                self.C("Bank transfer, please." if self.rmode == "Bank transfer" else "Can you send it by UPI? That's fastest.")
                self.A(f"{self.rmode} it is.")
        self.ticket = str(r.randint(100000, 999999))
        self.A(f"I'm raising the ticket now. Your ticket number is {self.ticket}.")
        self.C(f"Let me write it down. {self.ticket if r.random() < 0.5 else indgroup(int(self.ticket))}?")
        self.A("That's right.")
        self.C("And when will this be sorted?")
        first_d = self.call_date + timedelta(days=r.randint(3, 10))
        days = r.choice([7, 10, 12, 14, 15, 21])
        if r.random() < 0.55:
            self.A(f"You should have it by {spoken_date(first_d, r)}.")
            self.C("Okay.")
            self.A(f"Sorry, one second, I'm seeing a note here. Accounts is closing the month and approvals are slow. They can't make {spoken_date(first_d, r)}. "
                   + (f"It'll be {rel_days(days, r)}." if self.date_stated else f"It'll be {spoken_date(self.call_date + timedelta(days=days), r)}."))
            self.C("Bit long, but fine, as long as it actually comes.")
        else:
            self.A(f"It will be resolved by {spoken_date(self.call_date + timedelta(days=days), r)}.")
            self.C("Okay, please don't let it slip.")
        self.resolve = self.call_date + timedelta(days=days)
        self.log.append(("resolve", self.resolve))
        self.ask_email()
        self.closing()
        return True

    def compute(self):
        live = [it for it in self.items if not it["withdrawn"]]
        return {"n_items": len(live), "units": num(sum(it["qty"] for it in live)),
                "pct": num(self.refund / self.bill * 100) if self.refund is not None else None,
                "res_days": (self.resolve - self.call_date).days if self.date_stated else None,
                "age": (self.call_date - self.bill_date).days if self.date_stated else None}

    def fields(self, rng):
        c = self.compute()
        facts = {"ticket": self.ticket, "invoice": self.inv, "cid": self.cid, "ctype": self.ctype,
                 "bill_date": self.bill_date.isoformat(), "bill": num(self.bill), "refund": self.refund, "rmode": self.rmode,
                 "resolve": self.resolve.isoformat(), "rep": self.agent, "company": self.cco,
                 "call_date": self.call_date.isoformat() if self.date_stated else None, "email": self.email}
        return facts, c


SD = {
    "ticket": ("Ticket number the agent gave, digits only.", "string", ["ticket_number", "ticket_id"]),
    "invoice": ("Invoice number in question (after any correction), digits only.", "string", ["invoice_number", "invoice_no"]),
    "cid": ("Customer ID, digits only.", "string", ["customer_id", "account_number"]),
    "ctype": ("What the complaint is about.", "string", ["complaint_type", "issue"]),
    "bill_date": ("Date of that invoice, ISO 8601 (YYYY-MM-DD).", "string", ["bill_date", "invoice_date"]),
    "bill": ("Amount on the invoice in INR. Give a JSON number without currency symbols, units or thousands separators.", "number", ["invoice_amount", "billed_amount"]),
    "refund": ("Refund or credit agreed in INR. Give a JSON number without currency symbols, units or thousands separators.", "number", ["refund_amount"]),
    "rmode": ("How the customer will be compensated.", "string", ["refund_mode", "compensation_mode"]),
    "resolve": ("Date the agent finally promised it would be resolved by, ISO 8601 (YYYY-MM-DD).", "string", ["resolve_by", "resolution_date"]),
    "rep": ("First name of the supplier's agent.", "string", ["representative", "agent_name"]),
    "company": ("Customer's company name exactly as said.", "string", ["company"]),
    "email": ("Customer's email address, if given.", "string", ["customer_email", "email"]),
    "call_date": ("Date of the call, ISO 8601 (YYYY-MM-DD).", "string", ["date_of_call", "call_date"]),
    "n_items": ("Number of items the complaint covers (after any withdrawn). Give a JSON integer.", "integer", ["items_in_complaint", "affected_item_count"]),
    "units": ("Sum of the quantities of the items the complaint covers. Give a JSON number without currency symbols, units or thousands separators.", "number", ["units_affected"]),
    "pct": ("Agreed refund or credit as a percentage of the billed amount, rounded to 2 decimals. Give a JSON number without currency symbols, units or thousands separators.", "number", ["refund_percent_of_bill", "refund_share"]),
    "res_days": ("Days from the call date to the promised resolution date. Give a JSON integer.", "integer", ["resolution_days", "days_until_resolution"]),
    "age": ("Days from the invoice date to the call date. Give a JSON integer.", "integer", ["invoice_age_days", "days_since_invoice"]),
}


def select_fields(facts, comp, table, rng):
    facts, comp = dict(facts), dict(comp)
    if "total" in facts and rng.random() < 0.4:   # order value sometimes lives in the computed group
        comp = {"total": facts.pop("total"), **comp}
    fk = list(facts)
    nulls = [k for k in fk if facts[k] is None]
    vals = [k for k in fk if facts[k] is not None]
    ck = list(comp)
    nonnull_c = [k for k in ck if comp[k] is not None]
    null_c = [k for k in ck if comp[k] is None]
    n_comp = rng.randint(4, min(7, len(ck)))
    n_null_c = min(len(null_c), rng.choice([0, 1, 1, 2]))
    sel_c = rng.sample(null_c, n_null_c) + rng.sample(nonnull_c, min(len(nonnull_c), n_comp - n_null_c))
    if len(sel_c) < 4:
        sel_c += [k for k in null_c if k not in sel_c][:4 - len(sel_c)]
    n_null_c = sum(1 for k in sel_c if comp[k] is None)
    n_null = min(len(nulls), max(0, rng.choice([1, 1, 2, 2, 3]) - n_null_c))
    if n_null_c == 0 and nulls:
        n_null = max(1, n_null)
    sel_n = rng.sample(nulls, n_null)
    target = rng.randint(8, 14)
    sel_v = rng.sample(vals, max(1, min(len(vals), target - len(sel_c) - len(sel_n))))
    fields = []
    for k in fk:
        if k in sel_v or k in sel_n:
            desc, typ, names = table[k]
            if k == "company" and rng.random() < 0.4:
                fields.append(Field(("customer", "company"), typ, desc, facts[k]))
            else:
                fields.append(Field((rng.choice(names),), typ, desc, facts[k]))
    for k in ck:
        if k in sel_c:
            desc, typ, names = table[k]
            fields.append(Field(("computed", rng.choice(names)), typ, desc, comp[k]))
    return fields


# ======================================================================================================= v3 train styles
# ivr_transfer  IVR menu + hold, agent 1 takes the call, transfers to agent 2 who reads back and gets corrected
# asr_diar      ASR transcript with diarization errors (label switches mid-sentence, spurious third speaker, merged
#               words, homophone slips) + an agent mishearing a quantity that the customer corrects
# callback_note CRM callback note (with a tentative, sometimes wrong reference) followed by the returned call
# two_call      original call + follow-up call days later that changes things; final values come from the follow-up
V3_STYLES = ["ivr_transfer", "asr_diar", "callback_note", "two_call"]
MISHEAR = {13: 30, 14: 40, 15: 50, 16: 60, 17: 70, 18: 80, 19: 90, 30: 13, 40: 14, 50: 15, 60: 16, 70: 17, 80: 18, 90: 19}
HOMO = [("right", "write"), ("week", "weak"), ("there", "their"), ("here", "hear"), ("sure", "shore"), ("would", "wood"),
        ("for", "four"), ("one moment", "one mom and"), ("please", "pleas"), ("okay", "ok a"), ("check", "Czech"), ("rate", "eight")]
HOMO = [h for h in HOMO if h[0] not in ("for", "rate")]       # never touch words that sit next to numbers


def _pick_other(rng, name):
    return rng.choice([f for f in FIRST if f != name])


class V3Mixin:
    def __init__(self, rng, style, kind):
        super().__init__(rng, style, kind)
        r = self.rng
        self.transferred = False
        if style in ("two_call", "callback_note"):
            self.date_stated = True
        if style == "ivr_transfer":
            self.agent1 = self.agent
            self.agent2 = _pick_other(r, self.agent)
            want = "new orders" if kind == "order" else "billing and invoice queries"
            opts = [o for o in ["new orders", "billing and invoice queries", "order status", "dealer enquiries", "technical support"] if o != want]
            opts = r.sample(opts, 3) + [want]
            r.shuffle(opts)
            self.menu = list(enumerate(opts, 1))
            self.ivr_option = next(d for d, o in self.menu if o == want)
        if style == "callback_note":
            self.agent0 = _pick_other(r, self.agent)
            self.cb_phone = f"+91 {r.choice('6789')}{r.randint(1000, 9999)} {r.randint(10000, 99999)}" if r.random() < 0.7 else f"0{r.randint(20, 99)}-{r.randint(2000000, 7999999)}"
            self.note_dt = self.call_date - timedelta(days=r.choice([0, 1, 1, 2]))

    def A(self, t):
        self.u.append(("A2" if self.transferred else "A", t))

    def hook(self, name):
        r = self.rng
        if name == "opened" and self.style == "callback_note":
            self.C(r.choice([f"I'm returning a missed call, I think {self.agent0} from your side had called me back.",
                             f"I had left a voicemail and got a message from {self.agent0} to call back."]))
            self.A(r.choice(["Yes, I can see the callback note here. Let's go through it properly.",
                             f"Yes, {self.agent0} has left a note for this. I'll take it from here."]))
        if name != "items_done":
            return
        if self.style == "ivr_transfer":
            dept = "order desk" if self.kind == "order" else "billing team"
            self.A(r.choice([f"{self.hon.capitalize()}, I'll transfer you to my colleague {self.agent2} from the {dept}, who will complete this. Please hold.",
                             f"Let me put you through to {self.agent2} in the {dept}, they will finish this with you. One moment please."]))
            self.C("Okay.")
            self.transferred = True
            self.transfer_at = len(self.u)
            self.A(r.choice([f"Hello, {self.agent2} here from the {dept}. I've got {self.agent1}'s notes. Let me just read back what I have.",
                             f"Hi, this is {self.agent2}. {self.agent1} has passed on the details, let me confirm them with you."]))
            self.agent = self.agent2
            self._readback(wrong=True)
        elif self.style == "asr_diar":
            self._readback(wrong=False, mishear=True)

    def _live(self):
        return [it for it in self.items if not it.get("dropped") and not it.get("withdrawn")]

    def _readback(self, wrong=False, mishear=False):
        r = self.rng
        live = self._live()
        bad = None
        if mishear:
            c = [it for it in live if it["qty"] in MISHEAR]
            if not c:
                return
            bad = r.choice(c)
            w = MISHEAR[bad["qty"]]
            self.A(f"So that's {w} {plural(bad['unit'], w)} of {bad['desc']}, right?")
            self.C(r.choice([f"No, no, {bad['qty']}. {' '.join(str(bad['qty']))}. Not {w}.", f"Not {w}, {bad['qty']}. I said {words(bad['qty'])}."]))
            self.A(f"Sorry, the line is breaking. {bad['qty']} {plural(bad['unit'], bad['qty'])}, corrected.")
            return
        if wrong:
            bad = r.choice(live)
        parts = []
        for it in live:
            q = it["qty"]
            if it is bad:
                q = q + r.choice([q, max(1, q // 2), 5, 10]) if r.random() < 0.6 else max(1, q - max(1, q // 2))
                if q == it["qty"]:
                    q += 1
                bad_q = q
            parts.append(f"{it['desc']}, {q} {plural(it['unit'], q)}")
        self.A("; ".join(parts) + ".")
        if bad is not None:
            self.C(f"No, the {bad['desc']} is {bad['qty']}, not {bad_q}. {self.agent1} must have typed it wrong.")
            self.A(f"Sorry about that. {bad['desc'].capitalize()}, {bad['qty']} {plural(bad['unit'], bad['qty'])}. Corrected.")

    # ------------------------------------------------------------------ follow-up call (two_call)
    def build(self):
        super().build()
        if self.style == "two_call":
            self.followup()
        return True

    def followup(self):
        r = self.rng
        self.u1 = self.u
        self.u = []
        self.transferred = False
        self.date2 = self.call_date + timedelta(days=r.randint(2, 9))
        self.agent_f = self.agent if r.random() < 0.4 else _pick_other(r, self.agent)
        self.n_fu = 0
        self.log.append(("followup",))
        g = r.choice(["Good morning", "Good afternoon", "Hello"])
        self.A(f"{g}, {self.sup}, {self.agent_f} speaking.")
        if self.kind == "order":
            self.C(f"Hi {self.agent_f}, {self.cust} here. I placed an order on {spoken_date(self.call_date, r)}, order number {self.oid}. I need to change a couple of things.")
            live = self._live()
            self.A(f"Yes, I have it. {len(live)} items, delivery to {self.city} on {spoken_date(self.deliv, r)}. What would you like to change?")
            kinds = r.sample(["qty", "drop", "deliv", "decoy", "qty"], r.choice([1, 2, 2, 3]))
            if set(kinds) == {"decoy"}:
                kinds.append(r.choice(["qty", "deliv"]))
            for k in kinds:
                live = self._live()
                if k == "drop" and len(live) <= 2:
                    k = "qty"
                if k == "qty":
                    it = r.choice(live)
                    old = it["qty"]
                    nq = old * 2 if r.random() < 0.4 else max(1, old - max(1, old // 3))
                    if nq == old:
                        nq = old + 1
                    self.C(f"The {it['desc']}, please make it {spoken_qty(nq, r)} {plural(it['unit'], nq)} instead of {old}.")
                    if r.random() < 0.2 and nq > old:
                        mx = old + (nq - old) // 2
                        if mx not in (old, nq):
                            self.A(f"I can only do {mx} {plural(it['unit'], mx)} from stock for that date.")
                            self.C(f"Okay, {mx} then.")
                            nq = mx
                    self.A(f"Done, the {it['desc']} is now {nq} {plural(it['unit'], nq)}.")
                    it["qty"] = nq
                    self.log.append(("qty", it["i"], nq))
                    self.n_fu += 1
                elif k == "drop":
                    it = r.choice(live)
                    it["dropped"] = True
                    self.log.append(("drop", it["i"]))
                    self.C(f"And please remove the {it['desc']} completely, we don't need it any more.")
                    self.A(f"Okay, the {it['desc']} is removed.")
                    self.n_fu += 1
                elif k == "deliv":
                    ask = self.deliv + timedelta(days=r.choice([3, 5, 7, 10]))
                    self.C(f"Can you move the delivery to {spoken_date(ask, r)}? The site is not ready.")
                    if r.random() < 0.3:
                        alt = ask + timedelta(days=r.choice([2, 3, 4]))
                        self.A(f"{spoken_date(ask, r)} the truck is already booked elsewhere. Earliest after that is {spoken_date(alt, r)}.")
                        self.C("Fine, do that.")
                        ask = alt
                    else:
                        self.A(f"Yes, I've moved it to {spoken_date(ask, r)}.")
                    self.deliv = ask
                    self.log.append(("deliv", ask))
                    self.n_fu += 1
                else:
                    it = r.choice(live)
                    self.C(f"Also, any chance of a better rate on the {it['desc']}?")
                    self.A(f"Sorry, {self.hon}, the rate stays at {money(it['price'], r)}. That is already our best rate.")
                    self.C("Okay, no problem.")
        else:
            self.C(f"Hi, {self.cust} here. I'm calling about ticket {self.ticket}, for invoice {self.inv}.")
            self.A(f"Yes, I can see it. It's due to be resolved by {spoken_date(self.resolve, r)}.")
            kinds = r.sample(["mode", "resolve", "withdraw", "decoy"], r.choice([1, 2, 2]))
            if set(kinds) <= {"decoy", "mode", "withdraw"} and self.refund is None or set(kinds) == {"decoy"}:
                kinds.append("resolve")
            for k in kinds:
                live = self._live()
                if k == "mode" and self.refund is not None:
                    new = r.choice([m for m in ["Credit note", "Bank transfer", "UPI transfer"] if m != self.rmode])
                    self.C(f"Instead of {self.rmode.lower()}, can we take it as {new.lower()}?")
                    self.A(f"Sure, I've changed it. {new} it is.")
                    self.rmode = new
                    self.log.append(("rmode", new))
                    self.n_fu += 1
                elif k == "resolve":
                    new = self.resolve + timedelta(days=r.choice([-3, -2, 3, 4, 7]))
                    self.A(f"Also, an update from accounts: it will now be resolved by {spoken_date(new, r)}, not {spoken_date(self.resolve, r)}.")
                    self.C("Okay, noted.")
                    self.resolve = new
                    self.log.append(("resolve", new))
                    self.n_fu += 1
                elif k == "withdraw" and len(live) >= 2 and self.refund is not None:
                    it = r.choice(live)
                    it["withdrawn"] = True
                    self.log.append(("withdraw", it["i"]))
                    nref = num(round(self.refund * r.uniform(0.5, 0.85) / 50) * 50) or num(self.refund / 2)
                    self.C(f"One more thing, our stores found the {it['desc']} after all. Please take it out of the complaint.")
                    self.A(f"Okay, then the {it['desc']} comes out and the refund is revised to {money(nref, r)}.")
                    self.C("That's fair.")
                    self.refund = nref
                    self.log.append(("refund", nref))
                    self.n_fu += 2
                else:
                    self.C("Can it be done any faster?")
                    self.A(f"Sorry, {self.hon}, I can't promise anything earlier than {spoken_date(self.resolve, r)}.")
                    self.C("Okay.")
        self.A(r.choice(["Anything else?", "Is that all for today?"]))
        self.C(r.choice(["No, that's all. Thanks.", "That's it, bye."]))
        self.u2 = self.u
        self.u = self.u1

    # ------------------------------------------------------------------ rendering
    def _merge(self, u):
        r = self.rng
        utts = []
        for role, text in u:
            text = text.replace("..", ".").replace(". .", ".")
            if utts and utts[-1][0] == role and r.random() < 0.85:
                utts[-1] = (role, utts[-1][1] + " " + text)
            else:
                utts.append((role, text))
        return utts

    def protected(self):
        out = [self.cust, self.sup, self.agent, getattr(self, "cco", None), getattr(self, "email", None), getattr(self, "city", None)]
        out += [it["desc"] for it in self.items] + [getattr(self, x, None) for x in ("ctype", "rmode", "agent1", "agent2", "oid", "inv", "cid", "ticket")]
        return [x for x in out if x]

    def _safe_cut(self, text, k, prot):
        w = text.split(" ")
        if k <= 0 or k >= len(w) or re.search(r"\d", w[k - 1] + w[k]):
            return False
        a, b = " ".join(w[:k]), " ".join(w[k:])
        return all((p.lower() in a.lower()) or (p.lower() in b.lower()) for p in prot if p.lower() in text.lower())

    def render(self):
        r = self.rng
        st = self.style
        if st == "two_call":
            fmt = r.choice(["role", "named"])
            d1, d2 = self.call_date, self.date2
            f = r.choice(["long", "slash"])
            fd = (lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}") if f == "long" else (lambda d: f"{d.day:02d}/{d.month:02d}/{d.year}")
            h1 = r.choice([f"=== CALL 1 of 2 | {fd(d1)} | Inbound ===", f"--- Recording 1 ({fd(d1)}) ---", f"Call #1 - {fd(d1)}"])
            h2 = r.choice([f"=== CALL 2 of 2 | {fd(d2)} | Follow-up ===", f"--- Recording 2 ({fd(d2)}) - follow-up ---", f"Call #2 - {fd(d2)} (follow-up)"])
            return (h1 + "\n" + self._lines(self._merge(self.u1), fmt, {"A": self._first_agent, "A2": self._first_agent}) + "\n\n" + h2 + "\n"
                    + self._lines(self._merge(self.u2), fmt, {"A": self.agent_f, "A2": self.agent_f}))
        if st == "ivr_transfer":
            ivr = []
            menu = " ".join(f"For {o}, press {d}." for d, o in self.menu)
            ivr.append(("I", f"Thank you for calling {self.sup}. This call may be recorded for quality and training purposes. {menu} To repeat this menu, press star."))
            if r.random() < 0.4:
                wrong = r.choice([d for d, _ in self.menu if d != self.ivr_option])
                ivr.append(("K", f"[Caller pressed {wrong}]"))
                ivr.append(("I", f"You have selected {dict(self.menu)[wrong]}. To go back to the main menu, press star."))
                ivr.append(("K", "[Caller pressed *]"))
                ivr.append(("I", menu))
            ivr.append(("K", f"[Caller pressed {self.ivr_option}]"))
            ivr.append(("I", r.choice(["All our agents are currently busy. Your call is important to us. Please stay on the line.",
                                       "Please hold while we connect you to the next available agent."])))
            ivr.append(("K", f"[Hold music {r.randint(0, 2)}:{r.randint(5, 59):02d}]"))
            utts = ivr + self._merge(self.u[:self.transfer_at]) + [("K", "[Call transferred]")] + self._merge(self.u[self.transfer_at:])
            return self._lines(utts, r.choice(["named", "ts_named"]), {"A": self.agent1, "A2": self.agent2})
        if st == "callback_note":
            fmt = r.choice(["upper", "role", "named"])
            nd = self.note_dt
            ref = ""
            if self.kind == "support":
                inv_note = self.inv if r.random() < 0.5 else self.inv[:2] + self.inv[3] + self.inv[2] + self.inv[4:]
                ref = f"Re: dispute on invoice {inv_note} (number as per voicemail, to be verified)."
            else:
                ref = r.choice(["Wants to place a fresh order for site, needs rates.", "New order enquiry, mixed items, wants delivery date commitment."])
            note = (f"CALLBACK NOTE  (logged {nd.day:02d}/{nd.month:02d}/{nd.year} {r.randint(9, 18):02d}:{r.randint(0, 59):02d} by {self.agent0})\n"
                    f"Caller: {self.cust}" + (f", {self.cco}" if self.cco and r.random() < 0.6 else "") + "\n"
                    f"Callback no.: {self.cb_phone}\nReason: {ref}\nPriority: {r.choice(['Normal', 'High', 'Normal'])}\n"
                    f"Status: Customer returned the call. Transcript below.\n" + r.choice(["---- TRANSCRIPT ----", "=" * 40, "Transcript:"]))
            return note + "\n" + self._lines(self._merge(self.u), fmt, {"A": self.agent, "A2": self.agent})
        # asr_diar
        utts = self._merge(self.u)
        prot = self.protected()
        out = []
        for role, text in utts:
            w = text.split(" ")
            if len(w) > 8 and r.random() < 0.18:
                for _ in range(6):
                    k = r.randint(3, len(w) - 2)
                    if self._safe_cut(text, k, prot):
                        out.append((role, " ".join(w[:k])))
                        out.append(("C" if role == "A" else "A", " ".join(w[k:])))
                        break
                else:
                    out.append((role, text))
            else:
                out.append((role, text))
            if r.random() < 0.06:
                out.append(("X", r.choice(["mm-hmm", "yeah", "okay", "uh"])))
        res = []
        for role, text in out:
            words_ = text.split(" ")
            for i in range(len(words_) - 1):
                a, b = words_[i], words_[i + 1]
                if r.random() < 0.025 and re.fullmatch(r"[a-z']+", a) and re.fullmatch(r"[a-z']+", b):
                    cand = words_[:i] + [a + b] + words_[i + 2:]
                    if all((p.lower() in " ".join(cand).lower()) for p in prot if p.lower() in text.lower()):
                        words_ = cand
                        break
            text = " ".join(words_)
            for a, b in HOMO:
                if r.random() < 0.05 and re.search(rf"\b{a}\b", text):
                    cand = re.sub(rf"\b{a}\b", b, text, count=1)
                    if all((p.lower() in cand.lower()) for p in prot if p.lower() in text.lower()):
                        text = cand
            if r.random() < 0.3:
                text = re.sub(r"[,.?!](?=\s)", "", text)
            res.append((role, text))
        return self._lines(res, r.choice(["spk_a", "spk_b", "spk_c"]), {"A": self.agent, "A2": self.agent})

    @property
    def _first_agent(self):
        return getattr(self, "agent_c1", self.agent)

    def _lines(self, utts, fmt, names):
        r = self.rng
        lines, t = [], r.uniform(0, 3)
        cust = self.cust.split()[0]
        for role, text in utts:
            ts = int(t)
            mmss = f"{ts // 60:02d}:{ts % 60:02d}"
            hms = f"{ts // 3600:02d}:{ts // 60 % 60:02d}:{ts % 60:02d}"
            if role == "K":
                lines.append(text)
                t += 3
                continue
            if role == "I":
                lab = "IVR"
            elif role == "X":
                lab = None
            elif fmt == "role":
                lab = "Agent" if role in ("A", "A2") else "Customer"
            elif fmt == "upper":
                lab = "AGENT" if role in ("A", "A2") else "CALLER"
            elif fmt in ("named", "ts_named"):
                lab = f"Agent ({names[role]})" if role in ("A", "A2") else f"Customer ({cust})"
            else:
                lab = None
            if fmt == "ts_named" and role != "X":
                lines.append(f"[{hms}] {lab}: {text}")
            elif fmt == "spk_a":
                lab = {"A": "spk_0", "C": "spk_1", "X": "spk_2"}[role]
                lines.append(f"{lab} ({ts // 60}:{ts % 60:02d}.{r.randint(0, 9)}): {text}")
            elif fmt == "spk_b":
                lab = {"A": "SPEAKER_A", "C": "SPEAKER_B", "X": "SPEAKER_C"}[role]
                lines.append(f"[{hms}] {lab}: {text}")
            elif fmt == "spk_c":
                lab = {"A": "S1", "C": "S2", "X": "S3"}[role]
                lines.append(f"{lab} {mmss}  {text}")
            elif lab is None:
                lines.append(f"[{r.choice(['mm-hmm', 'crosstalk'])}]")
            else:
                lines.append(f"{lab}: {text}")
            t += max(1.5, len(text) / 15.0) + r.uniform(0.2, 1.5)
        return "\n".join(lines)

    # ------------------------------------------------------------------ fields
    def fields_v3(self, rng):
        facts, comp = self.fields(rng)
        table = dict(OD if self.kind == "order" else SD)
        st = self.style
        if self.kind == "support":     # explicit classification (the label itself need not be spoken verbatim)
            table["ctype"] = ("Classification of the complaint, one of: " + ", ".join(f"'{x}'" for x in COMPLAINTS) + ".", "string", ["complaint_type", "issue_category"])
        if st == "ivr_transfer":
            facts.pop("rep", None)
            facts["first_agent"] = self.agent1
            facts["final_agent"] = self.agent2
            facts["ivr_option"] = self.ivr_option
            table["first_agent"] = ("First name of the agent who first took the call, before the transfer.", "string", ["first_agent", "initial_agent"])
            table["final_agent"] = ("First name of the agent who completed the call after the transfer.", "string", ["final_agent", "closing_agent"])
            table["ivr_option"] = ("Digit of the IVR menu option the caller finally selected to reach the right team. Give a JSON integer.", "integer", ["ivr_option", "ivr_menu_choice"])
        elif st == "callback_note":
            facts["cb_phone"] = self.cb_phone
            facts["noted_by"] = self.agent0
            table["cb_phone"] = ("Callback phone number written in the callback note, exactly as written.", "string", ["callback_number", "callback_phone"])
            table["noted_by"] = ("First name of the person who logged the callback note.", "string", ["note_logged_by", "callback_logged_by"])
            table["rep"] = ("First name of the supplier's agent who handled the returned call.", "string", ["representative", "agent_name"])
        elif st == "two_call":
            facts["rep"] = self.agent_f
            table["rep"] = ("First name of the supplier's agent on the follow-up call.", "string", ["followup_agent", "agent_on_followup"])
            facts["date2"] = self.date2.isoformat()
            table["date2"] = ("Date of the follow-up call, ISO 8601 (YYYY-MM-DD).", "string", ["followup_date", "second_call_date"])
            table["call_date"] = ("Date of the first call, ISO 8601 (YYYY-MM-DD).", "string", ["first_call_date", "original_call_date"])
            comp["gap"] = (self.date2 - self.call_date).days
            comp["n_fu"] = self.n_fu
            table["gap"] = ("Days between the first call and the follow-up call. Give a JSON integer.", "integer", ["days_between_calls"])
            table["n_fu"] = ("Number of changes agreed on the follow-up call (each quantity change, removed item, delivery-date change, compensation-mode change, resolution-date change, withdrawn item or refund revision counts as one; declined requests do not count). Give a JSON integer.",
                             "integer", ["followup_change_count", "changes_on_followup"])
            if self.kind == "order":
                table["days"] = ("Days from the first call's date to the final agreed delivery date. Give a JSON integer.", "integer", ["days_until_delivery", "lead_time_days"])
                table["deliv"] = ("Delivery date finally agreed (after the follow-up), ISO 8601 (YYYY-MM-DD).", "string", ["delivery_date", "final_delivery_date"])
            else:
                table["res_days"] = ("Days from the first call's date to the final promised resolution date. Give a JSON integer.", "integer", ["resolution_days", "days_until_resolution"])
                table["age"] = ("Days from the invoice date to the first call's date. Give a JSON integer.", "integer", ["invoice_age_days", "days_since_invoice"])
        return facts, comp, table


class OrderCallV3(V3Mixin, OrderCall):
    pass


class SupportCallV3(V3Mixin, SupportCall):
    pass


QUESTIONS = ["What was finally agreed on this call? Use the schema.", "Listen to the call transcript and fill in the schema.",
             "Extract the details agreed on this phone call."]
STYLES_TRAIN = ["spk_ts", "spk_ts", "spk_ts", "role", "role", "role", "hms_named"]
STYLE_DEV = "outbound"


def gen_one(rng, split, idx, name, kind, styles=None):
    k = kind if kind != "mix" else ("order" if rng.random() < 0.55 else "support")
    fixed = rng.choice(styles) if split == "train" and styles and all(x in V3_STYLES for x in styles) else None
    for _ in range(50):
        style = STYLE_DEV if split == "dev" else (fixed or rng.choice(styles or STYLES_TRAIN))
        v3 = style in V3_STYLES
        if v3:
            call = (OrderCallV3 if k == "order" else SupportCallV3)(rng, style, k)
        else:
            call = (OrderCall if k == "order" else SupportCall)(rng, style, k)
        call.build()
        ctx = call.render()
        if not (3000 <= len(ctx) <= (15000 if not v3 else 18000)):
            continue
        if v3:
            facts, comp, table = call.fields_v3(rng)
        else:
            facts, comp = call.fields(rng)
            table = OD if k == "order" else SD
        fields = select_fields(facts, comp, table, rng)
        layout = "order_call" if k == "order" else "support_call"
        tags = {"src": name, "family": layout, "layout": layout, "style": style, "modality": "audio"}
        rec = make_record(f"{name}-{idx:05d}", ctx, rng.choice(QUESTIONS), fields, tags, rng)
        tags["schema_cx"] = "hard" if any(isinstance(v, dict) for v in rec["ground_truth"].values()) else "medium"
        rec["_call"] = call
        return rec
    raise RuntimeError("could not build call")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "dev"], default="train")
    ap.add_argument("--kind", choices=["order", "support", "mix"], default="mix")
    ap.add_argument("--styles", default=",".join(STYLES_TRAIN + V3_STYLES),
                    help="comma list of train styles (default: all train styles; old v1/v2 = spk_ts,spk_ts,spk_ts,role,role,role,hms_named)")
    a = ap.parse_args()
    styles = [x for x in a.styles.split(",") if x]
    assert all(x in STYLES_TRAIN + V3_STYLES for x in styles), styles
    rng = random.Random(a.seed * 1000003 + (777 if a.split == "dev" else 0) + 31)
    od = ROOT / "data" / ("pool" if a.split == "train" else "dev")
    od.mkdir(parents=True, exist_ok=True)
    with open(od / f"{a.out}.jsonl", "w") as f:
        for i in range(a.n):
            rec = gen_one(rng, a.split, i, a.out, a.kind, styles)
            rec.pop("_call")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {a.n} -> {od / (a.out + '.jsonl')}")


if __name__ == "__main__":
    main()
