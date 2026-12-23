"""Synthetic AMI-style multi-speaker design-meeting transcripts (layout family "meeting") for structured extraction
with arrays (lists of strings, lists of objects) and nested objects.

Each meeting is built from an explicit event list (meeting type, participants, agenda, financial targets with
corrections, feature proposals with status flips, design decisions that get revised, component/material choices that
change, evaluation scores that get corrected, cost estimates, action items with re-assignment, open questions, next
meeting). The ground truth is the FINAL state after replaying the events, computed in code. Every free-text value is a
short canonical phrase that is spoken verbatim in the transcript; numbers are spoken in words / digits.

Transcript styles (train): spk_ts     "[m:ss] SPEAKER_00: ..." (practice-like; often uppercase ASR without punctuation)
                           name_role  "Kate (Marketing Expert): ..."
                           letter     "A: ... / B: ..."
           v3 (train): zoom "Name  0:12:05" header lines; minutes_transcript (minutes header + raw transcript);
                       short_review (2-3 people); plus concern / survey / requirement / rejection-reason / slogan /
                       unit-conversion / proposer fields (SchemaBuilder f_* v3 families).
Held-out style (dev only): hms_spk    "(00:12:05) Speaker 3: ..." with heavily interleaved short turns.

  python generators/docs_meeting.py --n 1500 --seed 1 --out meeting_v1 --split train
  python generators/docs_meeting.py --n 100 --seed 9001 --out meeting_dev --split dev
"""
import argparse, json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.docgen import PROMPT_VARIANTS  # noqa: E402
from common.prompting import SYSTEM_PROMPT, user_message  # noqa: E402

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
    return str(n)


def P(x):
    """Protected span: spoken verbatim, never touched by disfluency insertion or turn splitting."""
    return "\x01" + str(x) + "\x02"


# ----------------------------------------------------------------------------------------------------------------
# domain data (all invented; nothing copied from the practice set)
# ----------------------------------------------------------------------------------------------------------------
NAMES = ["Kate", "Tom", "Priya", "Lukas", "Sofia", "Daniel", "Hannah", "Marco", "Aisha", "Jonas", "Emma", "Rafael",
         "Ines", "Oliver", "Mei", "Sanjay", "Clara", "Ben", "Fatima", "Pieter", "Laura", "Nikolai", "Tomasz", "Chloe",
         "Ahmed", "Julia", "Elena", "Kofi", "Rosa", "Felix", "Nadia", "Henrik", "Lucy", "Matteo", "Yuki", "Isaac",
         "Zoe", "Arjun", "Maya", "Pablo", "Anna", "David", "Leila", "Callum", "Ingrid", "Omar", "Beatrice", "Rory",
         "Gemma", "Viktor", "Amara", "Finn", "Lena", "Hugo", "Siobhan", "Karim", "Agnes", "Teodor", "Noor", "Esther"]
ROLES = ["Project Manager", "Marketing Expert", "User Interface Designer", "Industrial Designer"]
ROLE5 = ["Finance Officer", "Sales Representative"]
CO_A = ["Nordlicht", "Bluecastle", "Vantor", "Kestrel", "Ostara", "Brightwave", "Halvard", "Lumora", "Tessaro",
        "Quillon", "Redmarsh", "Silvan", "Orbis", "Pellworth", "Arcadia", "Zephyrine"]
CO_B = ["Devices", "Electronics", "Home Tech", "Appliances", "Design Group", "Consumer Products", "Labs"]
CODENAMES = ["Falcon", "Pebble", "Aurora", "Juniper", "Comet", "Harbour", "Maple", "Orion", "Tango", "Willow", "Cobalt",
             "Saffron", "Quartz", "Lynx", "Nimbus", "Breeze", "Kiwi", "Ember", "Atlas", "Marble"]
COLOURS = ["yellow", "dark grey", "red", "white", "black", "lime green", "navy blue", "orange", "silver", "turquoise",
           "burgundy", "pale blue"]
SHAPES = ["curved", "rectangular", "round", "slim and flat", "oval", "teardrop shaped", "square with rounded corners"]
FINISHES = ["matte finish", "glossy finish", "soft touch finish", "brushed finish", "textured finish"]
TARGET_GROUPS = ["teenagers", "young professionals", "15 to 35 year olds", "people over 60", "families with young children",
                 "students", "tech enthusiasts", "first-time buyers"]
MARKETS = ["international", "european", "domestic", "north american", "asian", "scandinavian"]
SLOGANS = ["comfort in every detail", "smart living made simple", "built around you", "less buttons more life",
           "made to be used", "design you can feel", "simply better every day", "your home your rules",
           "small thing big difference", "technology with a smile", "made for real life", "feel the difference"]
CURRENCIES = [("euros", "euro"), ("euros", "euro"), ("euros", "euro"), ("pounds", "pound"), ("dollars", "dollar")]
MEETING_TYPES = {"kickoff": "kickoff meeting", "functional": "functional design meeting",
                 "conceptual": "conceptual design meeting", "detailed": "detailed design meeting"}
REASONS = ["it's cheaper", "the supplier can't deliver the other one in time", "it fits the budget better",
           "it's easier to produce", "it feels nicer in the hand", "it's more robust", "it's lighter"]
DUES = ["next meeting", "tomorrow", "Friday", "end of the week", "Monday morning", "after lunch", "Wednesday"]
NEXT_MEETINGS = ["in thirty minutes", "after lunch", "tomorrow morning", "on Thursday at ten", "next Monday",
                 "in forty minutes", "on Wednesday afternoon", "in an hour"]
OPENQ_GENERIC = ["the packaging design", "which supplier to use", "the warranty period", "the launch date",
                 "the instruction manual", "the retail partners", "the name of the product", "the recycling scheme"]
CRIT_GENERIC = ["ease of use", "looks", "robustness", "technology", "size and weight", "value for money",
                "fits the trend", "fancy look and feel", "learnability", "comfort"]

PRODUCTS = [
    dict(name="remote control", features=[
        "voice recognition", "backlit buttons", "lcd screen", "scroll wheel", "remote finder", "rechargeable base station",
        "glow in the dark case", "programmable favourite buttons", "child lock", "motion sensor",
        "universal tv and dvd control", "interchangeable covers", "large volume buttons", "teletext button"],
        components={"case material": ["plastic", "rubber", "titanium", "wood", "latex"],
                    "power source": ["standard batteries", "rechargeable batteries", "solar cells", "kinetic charger"],
                    "chip": ["simple chip", "regular chip", "advanced chip"],
                    "button type": ["push buttons", "scroll wheel buttons", "touch pad"]},
        nouns=["the channel buttons", "the infrared signal", "the sofa", "the tv menu", "the old remotes",
               "the batteries", "the little rubber feet", "the number pad"],
        crit=["easy to find", "button feel"], openq=["the battery cover", "the tv brand compatibility"]),
    dict(name="coffee machine", features=[
        "milk frother", "built-in grinder", "bean to cup mode", "cup warmer", "timer start", "app control",
        "descaling alert", "water filter", "double shot button", "hot water spout", "auto shut-off",
        "adjustable strength", "pod compatibility", "large water tank"],
        components={"housing material": ["stainless steel", "plastic", "brushed aluminium", "matte ceramic"],
                    "heating system": ["thermoblock", "single boiler", "dual boiler"],
                    "pump": ["vibration pump", "rotary pump"],
                    "control panel": ["push buttons", "touch panel", "rotary dial"]},
        nouns=["the drip tray", "the beans", "the morning rush", "the kitchen counter", "the espresso cups",
               "the cleaning", "the office kitchen", "the old filter machines"],
        crit=["coffee quality", "noise level"], openq=["the capsule partnership", "the descaling liquid"]),
    dict(name="smart speaker", features=[
        "far-field microphones", "mute switch", "stereo pairing", "bluetooth input", "battery pack",
        "physical volume ring", "privacy shutter", "multi-room audio", "line out port", "ambient light", "alarm clock mode",
        "touch controls", "child profiles"],
        components={"grille material": ["fabric grille", "metal grille", "wood grille"],
                    "speaker driver": ["single full-range driver", "two-way driver", "driver with passive radiator"],
                    "processor": ["basic chip", "mid-range chip", "high-end chip"],
                    "power": ["mains adapter", "usb-c power", "internal battery"]},
        nouns=["the bass", "the living room", "the wake word", "the streaming apps", "the bookshelf", "the kitchen radio",
               "the neighbours", "the playlists"],
        crit=["sound quality", "privacy"], openq=["the voice assistant partner", "the streaming licences"]),
    dict(name="e-bike display", features=[
        "turn-by-turn navigation", "battery range estimate", "usb charging port", "bluetooth app sync", "anti-theft alarm",
        "walk assist button", "backlight sensor", "heart rate pairing", "gear indicator", "trip computer",
        "speed limiter setting", "service reminder"],
        components={"screen type": ["monochrome lcd", "colour tft", "e-ink panel"],
                    "housing material": ["polycarbonate", "aluminium", "rubberised plastic"],
                    "mount": ["handlebar clamp", "stem mount", "quick release mount"],
                    "control unit": ["three-button remote", "joystick remote", "touch screen"]},
        nouns=["the rain", "the commuters", "the handlebar", "the motor", "the cold weather", "the bike shops",
               "the gloves", "the sunlight"],
        crit=["readability in sunlight", "weather resistance"], openq=["the motor brand compatibility", "the bike shop training"]),
    dict(name="thermostat", features=[
        "geofencing", "weekly schedule", "humidity sensor", "open window detection", "energy report",
        "voice assistant support", "child lock", "holiday mode", "room-by-room zoning", "learning mode", "boost button",
        "frost protection"],
        components={"display": ["e-ink display", "colour touchscreen", "segment lcd"],
                    "casing material": ["white plastic", "brushed steel", "bamboo"],
                    "sensor": ["basic temperature sensor", "temperature and humidity sensor", "presence sensor"],
                    "connectivity": ["wifi", "zigbee", "wired bus"]},
        nouns=["the heating bill", "the radiators", "the boiler", "the hallway wall", "the winter", "the landlords",
               "the installers", "the old dial thermostats"],
        crit=["energy saving", "installation effort"], openq=["the installer network", "the boiler compatibility list"]),
    dict(name="electric toothbrush", features=[
        "pressure sensor", "two-minute timer", "travel case", "app brushing coach", "uv sanitiser",
        "replacement head reminder", "whitening mode", "wireless charging stand", "quiet motor", "gum care mode",
        "battery indicator"],
        components={"handle material": ["plastic", "rubber grip", "aluminium"],
                    "motor": ["oscillating motor", "sonic motor"],
                    "battery": ["nickel battery", "lithium battery"],
                    "charging": ["inductive charger", "usb charger"]},
        nouns=["the dentists", "the bathroom shelf", "the kids", "the brush heads", "the travel bag", "the mirror",
               "the sink", "the morning routine"],
        crit=["cleaning performance", "grip"], openq=["the brush head subscription", "the dentist endorsement"]),
    dict(name="baby monitor", features=[
        "night vision", "two-way talk", "temperature alert", "lullaby player", "breathing monitor", "pan and tilt camera",
        "split screen", "encrypted link", "sound activated screen", "night light", "out of range alarm"],
        components={"parent unit screen": ["three inch screen", "five inch screen", "audio only unit"],
                    "camera casing": ["plastic", "silicone", "soft rubber"],
                    "link": ["dect", "wifi", "own radio link"],
                    "power": ["mains adapter", "rechargeable battery"]},
        nouns=["the nursery", "the night feeds", "the grandparents", "the cot", "the parents", "the hallway",
               "the baby shops", "the sleep"],
        crit=["reliability", "picture quality"], openq=["the safety certification", "the app subscription"]),
    dict(name="fitness tracker", features=[
        "sleep tracking", "gps", "heart rate monitor", "swim proof case", "contactless payment", "always-on display",
        "stress tracking", "vibration alarm", "step goal", "music control", "fall detection", "blood oxygen sensor"],
        components={"strap material": ["silicone strap", "leather strap", "nylon strap", "metal strap"],
                    "screen": ["oled screen", "monochrome screen", "no screen"],
                    "battery": ["seven day battery", "fourteen day battery"],
                    "case material": ["aluminium case", "plastic case", "steel case"]},
        nouns=["the gym", "the runners", "the wrist", "the smartphone app", "the charging cable", "the joggers",
               "the shower", "the step counts"],
        crit=["wearing comfort", "battery life"], openq=["the app store listing", "the health data policy"]),
    dict(name="robot vacuum", features=[
        "lidar mapping", "self-emptying dock", "mopping pad", "no-go zones", "pet hair brush", "voice control",
        "carpet boost", "scheduled cleaning", "obstacle camera", "edge brush", "stair sensor"],
        components={"brush type": ["bristle brush", "rubber brush", "dual brushes"],
                    "navigation": ["gyroscope", "lidar", "camera"],
                    "bin size": ["small bin", "large bin"],
                    "body material": ["plastic", "glass top", "matte polymer"]},
        nouns=["the cats", "the sofa legs", "the carpets", "the dust", "the charging station", "the cables on the floor",
               "the stairs", "the kitchen tiles"],
        crit=["cleaning power", "noise level"], openq=["the spare parts pricing", "the app languages"]),
]

TASKS = {
    "Project Manager": ["write up the minutes", "send round the agenda", "update the budget sheet", "talk to management",
                        "book the next room"],
    "Marketing Expert": ["look at the user requirements", "do some market research", "check what the competitors charge",
                         "run a small user survey", "prepare the evaluation criteria", "look into current trends"],
    "User Interface Designer": ["work on the technical functions", "sketch the user interface",
                                "define the button layout", "draft the menu structure", "look at the display options"],
    "Industrial Designer": ["work on the working design", "check the component prices", "talk to the supplier",
                            "build the prototype", "look into the materials"],
    "Finance Officer": ["check the cost breakdown", "prepare the cost estimate"],
    "Sales Representative": ["ask the retailers", "check the shop prices"],
}

# ----------------------------------------------------------------------------------------------------------------
# filler (no extracted facts)
# ----------------------------------------------------------------------------------------------------------------
HEDGE = ["I think", "I mean", "you know", "well", "I guess", "honestly", "to be honest", "basically", "so", "like",
         "I dunno", "in my opinion", "kind of", "actually"]
PEOPLE = ["people", "users", "customers", "most people", "older people", "my parents", "young people", "everyone I asked",
          "the people in the survey", "a lot of users"]
OPIN = ["really care about", "don't really notice", "complain about", "always forget about", "are annoyed by",
        "love", "never look at", "keep asking about", "get confused by", "would pay more for good"]
TAILS = ["", " to be honest", " at least that's what I found", " which is interesting", " I suppose",
         " if you think about it", " but that's just my feeling", " more than you'd think", " all the time"]
SMALL = [
    ["did anyone else get stuck in traffic this morning", "yeah the bridge was completely blocked", "I took the train for once",
     "lucky you"],
    ["is the projector working", "I think you need to press the function key", "oh there it is", "magic"],
    ["sorry my laptop is being slow", "take your time", "it's doing an update of course", "always when you need it"],
    ["how was the weekend", "quiet mostly I just slept", "we went hiking actually", "in this weather", "it was fine on Sunday"],
    ["is there any coffee left", "I think there's some in the kitchen", "it's cold though", "I'll survive"],
    ["can everyone hear me", "yes", "the mic is a bit loud", "is that better", "yeah that's fine"],
    ["who took my pen", "it's right there next to your cup", "oh", "classic"],
    ["did you see the match last night", "no I fell asleep", "it was terrible anyway", "ha ha"],
    ["it's so warm in here", "should we open a window", "it's noisy outside though", "leave it then"],
    ["are we recording already", "I think so the light is on", "okay then behave everyone", "ha"],
    ["my battery is almost dead", "there's a charger over there", "thanks", "you can use mine"],
    ["the whiteboard pens are all dry", "try the blue one", "nope", "I'll just talk then"],
]
DIGRESS = [
    "my brother has one of those {other} and he never uses it, it just sits in a drawer",
    "funny story, my neighbour bought one of those expensive {other} and returned it after a week",
    "when I was a student we had this ancient {other} that only worked if you hit it",
    "I read an article about {noun} on the train, something about how nobody reads manuals any more",
    "my grandmother still asks me every Christmas how {noun} works, every single year",
    "we had a project like this at my old company and it went completely over time",
    "I was in the shop on Saturday and honestly half of the products there look the same",
    "my kids would probably break it in about five minutes, they break everything",
    "I spent like an hour yesterday trying to set up the wifi at my parents' place",
]
PRES = [
    "so this is just the overview slide, nothing special",
    "I did a bit of research on the web and looked at a few products in the shop",
    "the next slide is mostly pictures so I'll go through it quickly",
    "I'll skip this part because we talked about it last time",
    "um I have three slides, so it won't take long",
    "this one is a bit messy, sorry, I made it in a hurry this morning",
    "these numbers are from the survey the company did last year",
    "okay so the method, I basically compared what is already out there",
    "and here you can see a few examples of what competitors are doing",
]
REACT = ["interesting", "hmm okay", "yeah that makes sense", "right", "I didn't know that", "fair enough", "oh really",
         "that's a good point", "true", "okay", "hmm I'm not sure about that", "mm yeah"]
BC = ["yeah", "mm-hmm", "okay", "right", "uh-huh", "mm", "yep", "sure", "cool", "good", "yeah yeah", "oh okay", "hmm",
      "alright", "uh", "um", "yes"]
CLAUSES = ["it's mostly about convenience", "nobody really thinks about it until it breaks", "it's always the same problem",
           "it could actually be a selling point", "that's where the competitors are weak", "it gets annoying after a while",
           "people just want it to work", "it's more emotional than rational", "it depends a lot on the age group",
           "the cheap ones all feel the same", "you notice it the first week and then never again",
           "it's a bit of a hassle for older people", "the design really matters there", "it's hard to explain in a shop"]
QUOTES = ["it should just work", "it's too complicated", "it looks cheap", "they want something that lasts",
          "they never read the manual", "they'd pay a bit more if it looks nice", "it's always lost somewhere",
          "too many options", "it feels flimsy", "it's boring", "it should look modern", "the instructions are useless"]
STORIES = ["my flatmate spent a whole evening trying to get {noun} sorted", "at my old job we joked about {noun} every week",
           "my uncle refuses to touch anything with a screen", "my sister returned two of those because of {noun}",
           "I tested a competitor model last year and gave up after a day", "my dad still writes everything on paper",
           "the last time I bought one of these the box was bigger than the product",
           "a friend of mine works in a shop and says everybody asks about {noun}"]
QWORDS = ["what do you think about {noun}?", "do we know how many {people} actually care about {noun}?",
          "is {noun} really such a big deal?", "has anyone looked at {noun} yet?", "how important is {noun} for us?"]
ANSW = ["no idea, maybe we should ask.", "I'd say it matters, but not a lot.", "honestly, I haven't checked.",
        "probably more than we think.", "for some people, yeah.", "not really, I think.", "it depends who you ask.",
        "I can look into that.", "good question.", "hmm, hard to say."]
OTHER_PRODUCTS = ["bread makers", "smart watches", "food processors", "label printers", "air fryers", "drones",
                  "electric kettles", "e-readers", "massage chairs"]


# v3 (train-only) content: every phrase below is spoken verbatim and used as a canonical free-text answer
V3_STYLES = ["zoom", "minutes_transcript", "short_review"]
CONCERNS = ["it gets lost too easily", "the buttons are too small", "it looks old fashioned", "it is too complicated for older users",
            "the battery dies too quickly", "it feels cheap in the hand", "nobody understands the menu", "it is too noisy",
            "it scratches too easily", "the instructions are confusing", "it takes too long to set up"]
SURVEY = ["they would pay more for a nicer design", "they lose it at least once a week", "they only use a few of the functions",
          "they find the current ones ugly", "they want it to be rechargeable", "they never read the manual",
          "they would like voice control", "they find it too heavy", "they replace it within two years",
          "they bought it as a gift", "they compare prices online first"]
REQS = ["the company logo must be visible", "it must be easy to recycle", "it has to work for left-handed users",
        "no more than five main buttons", "it must survive a drop from table height", "it should be usable without the manual",
        "the packaging must be plastic free", "it has to match the rest of the product line", "it must be ready for the spring launch",
        "it must not need special tools to repair"]
REJ_REASONS = ["too expensive", "nobody in the survey asked for it", "it drains the battery", "it makes the product too big",
               "the competitors already do it better", "it is too hard to explain in the shop", "it adds too much to the production cost",
               "it breaks too easily", "it would delay the launch", "it confuses older users"]
TEAM_SLOGANS = ["always within reach", "simply yours", "the smart choice", "made to last", "less effort more fun", "built for everyday",
                "think small live big", "quiet power", "easy does it", "your daily companion", "clever by design", "one touch away"]
SURNAMES = ["Okafor", "Lindqvist", "Moreau", "Brennan", "Kowalski", "Haddad", "Novak", "Fischer", "Santos", "Whitaker", "Dubois",
            "Nakamura", "Ferreira", "Larsen", "Costa", "Murphy", "Weber", "Rossi", "Jansen", "Petrov"]


# ----------------------------------------------------------------------------------------------------------------
class Meeting:
    def __init__(self, rng, style):
        self.r = r = rng
        self.style = style
        self.v3 = style in V3_STYLES
        self.prod = r.choice(PRODUCTS)
        self.mtype = r.choice(["kickoff", "functional", "functional", "conceptual", "conceptual", "detailed", "detailed"])
        if style == "short_review":
            self.mtype = r.choice(["conceptual", "detailed", "detailed"])
        self.cur, self.cur1 = r.choice(CURRENCIES)
        n = 4 if r.random() < 0.8 else 5
        if style == "short_review":
            n = r.choice([2, 3, 3])
        names = r.sample(NAMES, n)
        roles = ROLES + ([r.choice(ROLE5)] if n == 5 else [])
        if style == "short_review":
            roles = ["Project Manager", "Industrial Designer", r.choice(["Marketing Expert", "User Interface Designer"])][:n]
        self.people = [dict(name=nm, role=rl) for nm, rl in zip(names, roles)]
        order = list(range(n))
        r.shuffle(order)                                   # speaker labels are arbitrary w.r.t. role
        for lab, i in enumerate(order):
            self.people[i]["idx"] = lab
        self.pm = self.people[0]
        self.events = []                                   # source of truth for GT
        self.segs = []                                     # list of list of turns; filler goes between segments
        self.cur_seg = []
        self.company = f"{r.choice(CO_A)} {r.choice(CO_B)}"
        self.project = f"Project {r.choice(CODENAMES)}"
        self.disfl = r.choice([0.02, 0.04, 0.06, 0.09])
        # facts the meeting will NOT state (-> null / [] in GT)
        self.absent = set(r.sample(["profit_target", "target_market", "next_meeting", "branding", "target_group",
                                    "open_questions", "cost_limit"], r.choice([1, 1, 2, 2, 3])))
        if self.v3:
            self.absent.add("branding")       # the v3 slogan discussion replaces the management branding line
            self.surname = dict(zip([p["name"] for p in self.people], r.sample(SURNAMES, len(self.people))))

    # ---------- helpers ----------
    def by_role(self, role):
        for p in self.people:
            if p["role"] == role:
                return p
        return self.pm

    def others(self, p):
        return [q for q in self.people if q is not p]

    def ev(self, **kw):
        self.events.append(kw)

    def say(self, p, text, tag=None):
        self.cur_seg.append([p["idx"], text, tag])

    def cut(self):
        if self.cur_seg:
            self.segs.append(self.cur_seg)
        self.cur_seg = []

    def react(self, p=None, k=1):
        for _ in range(k):
            q = self.r.choice(self.others(p) if p else self.people)
            self.say(q, self.r.choice(REACT))

    def h(self):
        return self.r.choice(HEDGE)

    def money(self, x):
        """spoken money; x is int or float with <=2 decimals."""
        r, cur = self.r, self.cur
        asr = self.casing != "clean"
        if float(x).is_integer():
            x = int(x)
            return r.choice([f"{words(x)} {cur}", f"{words(x)} {cur}"] + ([f"{x} {cur}"] if not asr else []))
        whole, cents = int(x), int(round((x - int(x)) * 100))
        opts = [f"{words(whole)} {cur} {words(cents)}", f"{words(whole)} point {' '.join(ONES[int(c)] for c in f'{cents:02d}'.rstrip('0'))} {cur}"]
        if cents == 50:
            opts += [f"{words(whole)} and a half {cur}"]
        if not asr:
            opts += [f"{x:.2f} {cur}"]
        return r.choice(opts)

    # ---------- blocks ----------
    def opening(self):
        r, pm = self.r, self.pm
        if r.random() < 0.7:
            self.small_talk()
        mt = MEETING_TYPES[self.mtype]
        self.ev(k="meeting_type", v=mt)
        self.say(pm, r.choice([f"okay, let's start. Welcome everyone to the {P(mt)}.",
                               f"right, um, so this is our {P(mt)}, thanks for coming.",
                               f"good morning everybody, welcome to the {P(mt)} of the project."]))
        self.ev(k="company", v=self.company)
        self.ev(k="project", v=self.project)
        self.ev(k="product", v=self.prod["name"])
        self.say(pm, r.choice([
            f"as you all know we're {P(self.company)}, and this is {P(self.project)}, we're designing a new {P(self.prod['name'])}.",
            f"just to remind everyone, the project is called {P(self.project)}, it's for {P(self.company)}, and the product is a {P(self.prod['name'])}.",
            f"so {P(self.project)}. The goal is a brand new {P(self.prod['name'])} for {P(self.company)}."]))
        # participants
        if self.mtype == "kickoff" or r.random() < 0.5:
            self.say(pm, r.choice(["let's do a quick round of introductions.", "maybe we all introduce ourselves first.",
                                   "for the recording, let's say who we are."]))
            for p in self.people:
                self.ev(k="participant", name=p["name"], role=p["role"])
                self.say(p, r.choice([f"hi, I'm {P(p['name'])}, I'm the {P(p['role'])}.",
                                      f"um, {P(p['name'])}, {P(p['role'])}.",
                                      f"yeah, hello, {P(p['name'])} here, I'll be the {P(p['role'])} on this project.",
                                      f"I'm {P(p['name'])} and I'm your {P(p['role'])}."]))
                if r.random() < 0.3:
                    self.react(p)
        else:
            parts = []
            for p in self.people:
                self.ev(k="participant", name=p["name"], role=p["role"])
                parts.append(r.choice([f"{P(p['name'])}, our {P(p['role'])}", f"{P(p['name'])} as {P(p['role'])}"]))
            self.say(pm, f"so present today we have {', '.join(parts[:-1])} and {parts[-1]}.")
            self.react()
        self.cut()

    def announce_agenda(self, items):
        r, pm = self.r, self.pm
        bits = []
        for i, (it, pres) in enumerate(items):
            self.ev(k="agenda_item", item=it, presenter=pres["name"])
            w = ["first", "then", "after that", "then", "next", "and then", "and finally"][min(i, 5)] if i < len(items) - 1 else "and finally"
            if pres is pm:
                bits.append(f"{w} {P(it)}, which I'll do")
            else:
                bits.append(f"{w} {P(it)} with {P(pres['name'])}")
        self.say(pm, r.choice(["so here's the agenda for today.", "okay, the agenda.", "let me go through the agenda."])
                 + " " + ", ".join(bits) + ".")
        self.react(pm)
        self.cut()

    def take_up(self, i, it, pres):
        r, pm = self.r, self.pm
        if pres is pm:
            t = r.choice([f"okay, next on the agenda is {P(it)}, that's me.", f"right, so {P(it)}. I'll go through that.",
                          f"moving on to {P(it)}."])
        else:
            t = r.choice([f"okay, next on the agenda is {P(it)}. {P(pres['name'])}, go ahead.",
                          f"right, {P(it)}, {P(pres['name'])}, over to you.",
                          f"so let's do {P(it)} now. {P(pres['name'])}?"])
        self.say(pm, t, tag=("agenda", i))
        if pres is not pm:
            self.say(pres, r.choice(["okay.", "sure, um, let me just get my slides.", "yep.", "alright."]))

    def fin_block(self):
        r, pm = self.r, self.pm
        sp = r.choice([25, 25, 30, 20, 35, 40, 49, 59, 79, 99, 120, 149, 22.5, 27.5])
        lim = round(sp * r.choice([0.4, 0.45, 0.5, 0.5]), 2)
        lim = round(round(lim * 2) / 2, 2) if lim > 10 else round(round(lim * 10) / 10, 1)
        if float(lim).is_integer():
            lim = int(lim)
        self.say(pm, r.choice(["so the financial side, management sent us the numbers.",
                               "um, a few things about money first.", "okay so finance, this is important."]))
        if r.random() < 0.3:
            wrong = sp + r.choice([5, 10, -5])
            self.say(pm, f"the selling price will be {P(self.money(wrong))}, no sorry, {P(self.money(sp))}, I misread that.")
            self.ev(k="fin", key="selling_price", v=wrong)
        else:
            self.say(pm, f"{self.h()}, the selling price {r.choice(['will be', 'is going to be', 'is set at'])} {P(self.money(sp))}.")
        self.ev(k="fin", key="selling_price", v=sp)
        self.react(pm)
        if "cost_limit" not in self.absent:
            self.say(pm, f"and the production cost {r.choice(['can not go above', 'is limited to', 'has to stay under', 'should be at most'])} {P(self.money(lim))} per unit.")
            self.ev(k="fin", key="cost_limit", v=lim)
            if r.random() < 0.35:
                q = r.choice(self.others(pm))
                self.say(q, f"sorry, was that {P(self.money(lim))} for the production cost?")
                self.say(pm, "yes, per unit.")
        if "profit_target" not in self.absent:
            pt = r.choice([5, 10, 15, 20, 25, 40, 50, 60, 75])
            self.say(pm, r.choice([f"we're aiming for a profit of {P(words(pt) + ' million ' + self.cur)}.",
                                   f"the profit target is {P(words(pt) + ' million ' + self.cur)} overall."]))
            self.ev(k="fin", key="profit_target", v=pt)
            self.pending_profit = pt
        if "target_market" not in self.absent:
            mk = r.choice(MARKETS)
            self.say(pm, f"and it will be sold on the {P(mk)} market.")
            self.ev(k="fin", key="target_market", v=mk)
        self.react(pm, r.choice([1, 2]))
        self.fin_sp = sp
        self.fin_lim = lim

    def fin_update(self):
        """later correction of a financial target (final value = this one)."""
        r, pm = self.r, self.pm
        cands = [e for e in self.events if e["k"] == "fin" and e["key"] in ("selling_price", "cost_limit", "profit_target")]
        if not cands:
            return
        key = r.choice(sorted({e["key"] for e in cands}))
        old = [e for e in cands if e["key"] == key][-1]["v"]
        if key == "profit_target":
            new = old + r.choice([5, 10, -5]) if old > 5 else old + 5
            new_s, old_s = words(new) + " million " + self.cur, words(old) + " million " + self.cur
            lab = "profit target"
        else:
            new = round(old + r.choice([2.5, 5, -2.5]) if key == "selling_price" else old + r.choice([0.5, 1, -0.5]), 2)
            if float(new).is_integer():
                new = int(new)
            new_s, old_s = self.money(new), self.money(old)
            lab = "selling price" if key == "selling_price" else "production cost limit"
        self.say(pm, r.choice([
            f"oh, one thing I forgot, I got an email this morning, the {lab} has changed, it's now {P(new_s)} instead of {P(old_s)}.",
            f"before I forget, management updated the {lab}. We said {P(old_s)}, but it's {P(new_s)} now."]))
        self.ev(k="fin", key=key, v=new)
        if key == "cost_limit":
            self.fin_lim = new
        self.react(pm, 2)

    def features_block(self, n, flips=True):
        r = self.r
        pool = [f for f in self.prod["features"] if f not in self.feat_used]
        feats = r.sample(pool, min(n, len(pool)))
        for f in feats:
            self.feat_used.add(f)
            pr = r.choice(self.people)
            self.ev(k="feat_prop", f=f, by=pr["name"])
            self.say(pr, r.choice([f"what about {P(f)}?", f"I was thinking we could add {P(f)}.",
                                   f"{self.h()}, one idea, {P(f)}.", f"maybe {P(f)} would be nice.",
                                   f"users in the survey really wanted {P(f)}."]))
            for _ in range(r.choice([1, 2, 3])):
                q = r.choice(self.others(pr))
                self.say(q, r.choice(["hmm, that could be expensive.", "yeah I like that.", "is that even possible with the budget?",
                                      "my parents would never use that.", "it's kind of a gimmick but people like gimmicks.",
                                      "how much would that add to the cost?", "I think the competitors already have that.",
                                      f"{self.h()} it depends on {r.choice(self.prod['nouns'])}."]))
            st = r.choices(["accepted", "rejected", "deferred"], [0.55, 0.3, 0.15])[0]
            self.set_feat(f, st)
        self.cut()

    def set_feat(self, f, st, pre=""):
        r = self.r
        if self.v3 and st == "rejected":
            why = r.choice(REJ_REASONS)
            self.say(self.pm, pre + r.choice([f"no, let's drop {P(f)}, {P(why)}.", f"{P(f)} is out, because {P(why)}.",
                                              f"let's not do {P(f)}, {P(why)}."]))
            self.ev(k="feat_status", f=f, st=st, why=why)
            return
        t = {"accepted": [f"okay, so {P(f)} is in.", f"let's keep {P(f)}.", f"right, we agree on {P(f)} then.",
                          f"fine, put down {P(f)} as accepted."],
             "rejected": [f"no, I think we drop {P(f)}.", f"{P(f)} is out, too expensive.", f"let's not do {P(f)}."],
             "deferred": [f"let's park {P(f)} for now and decide next time.", f"we'll come back to {P(f)} later, no decision yet."]}[st]
        self.say(self.pm, pre + r.choice(t))
        self.ev(k="feat_status", f=f, st=st)

    def feature_flip(self, only_drop=False):
        r = self.r
        st = {}
        for e in self.events:
            if e["k"] == "feat_status":
                st[e["f"]] = e["st"]
        cands = sorted(f for f in st if not only_drop or st[f] == "accepted")
        if not cands:
            return False
        f = r.choice(cands)
        if st[f] == "accepted" and self.v3:
            why = r.choice(REJ_REASONS)
            self.say(self.pm, f"about {P(f)}, I've thought again, we said yes, but let's take it out after all, {P(why)}.")
            self.ev(k="feat_status", f=f, st="rejected", why=why)
        elif st[f] == "accepted":
            self.say(self.pm, f"about {P(f)}, I've thought again, we said yes, but let's take it out after all, it's too much.")
            self.ev(k="feat_status", f=f, st="rejected")
        elif st[f] == "rejected":
            self.say(self.pm, f"we said no to {P(f)}, but I talked to engineering, it's cheap, so let's put it back in.")
            self.ev(k="feat_status", f=f, st="accepted")
        else:
            nst = r.choice(["accepted", "rejected"])
            self.set_feat(f, nst, pre="okay, the one we parked. ")
        self.react(self.pm)

    def decision(self, topic, opts):
        r, pm = self.r, self.pm
        a, b = r.sample(opts, 2)
        p1 = r.choice(self.others(pm))
        self.say(p1, f"for the {P(topic)} I'd go with {P(a)}.")
        if r.random() < 0.5 and [q for q in self.others(pm) if q is not p1]:
            p2 = r.choice([q for q in self.others(pm) if q is not p1])
            self.say(p2, f"hmm, {P(a)}? I'd rather have {P(b)}.")
            fin = r.choice([a, b])
        else:
            fin = a
        self.react()
        self.say(pm, r.choice([f"okay, let's go with {P(fin)} for the {P(topic)}.", f"so the {P(topic)} will be {P(fin)}, decided."]))
        self.ev(k="decision", topic=topic, v=fin)

    def decision_change(self):
        r, pm = self.r, self.pm
        dec = {}
        for e in self.events:
            if e["k"] == "decision":
                dec[e["topic"]] = e["v"]
        if not dec:
            return
        topic = r.choice(sorted(dec))
        pool = {"colour": COLOURS, "shape": SHAPES, "finish": FINISHES, "target group": TARGET_GROUPS}[topic]
        new = r.choice([x for x in pool if x != dec[topic]])
        self.say(pm, r.choice([f"actually, can we change the {P(topic)}? We said {P(dec[topic])}, but I think {P(new)} works better.",
                               f"one change on the {P(topic)}: not {P(dec[topic])} any more, we'll do {P(new)}."]))
        self.ev(k="decision", topic=topic, v=new)
        self.react(pm, 2)

    def trends_block(self):
        r = self.r
        mk = self.by_role("Marketing Expert")
        self.present(mk, r.randint(2, 5))
        if "target_group" not in self.absent:
            self.decision("target group", TARGET_GROUPS)
        if "branding" not in self.absent:
            col, slo = r.choice(COLOURS), r.choice(SLOGANS)
            self.say(self.pm, f"also, management wants the company colour, {P(col)}, on the product, and the slogan {P(slo)} somewhere visible.")
            self.ev(k="branding", colour=col, slogan=slo)
            self.react(self.pm)
        self.cut()

    def components_block(self):
        r = self.r
        ind = self.by_role("Industrial Designer")
        cats = list(self.prod["components"])
        r.shuffle(cats)
        for cat in cats[:r.choice([2, 3, 3, 4])]:
            opts = self.prod["components"][cat]
            ch = r.choice(opts)
            listing = ", ".join(P(o) for o in opts)
            self.say(ind, f"for the {P(cat)} we have a few options: {listing}. {self.h()}, I'd suggest {P(ch)}.")
            self.react(ind)
            if r.random() < 0.4:
                alt = r.choice([o for o in opts if o != ch])
                q = r.choice(self.others(ind))
                self.say(q, f"why not {P(alt)}?")
                self.say(ind, f"it's possible but {r.choice(['more expensive', 'harder to produce', 'heavier'])}.")
            self.say(self.pm, r.choice([f"okay, {P(ch)} for the {P(cat)} then.", f"fine, {P(cat)}: {P(ch)}."]))
            self.ev(k="comp", cat=cat, v=ch)
        self.cut()

    def component_change(self):
        r = self.r
        comp = {}
        for e in self.events:
            if e["k"] == "comp":
                comp[e["cat"]] = e["v"]
        if not comp:
            return
        cat = r.choice(sorted(comp))
        new = r.choice([o for o in self.prod["components"][cat] if o != comp[cat]])
        sp = r.choice([self.by_role("Industrial Designer"), self.pm])
        self.say(sp, r.choice([f"for the {P(cat)}, we said {P(comp[cat])}, but now {P(new)}, because {r.choice(REASONS)}.",
                               f"small change on the {P(cat)}: we go with {P(new)} instead of {P(comp[cat])}, {r.choice(REASONS)}."]))
        self.ev(k="comp", cat=cat, v=new)
        self.react(sp)

    def look_block(self):
        r = self.r
        for topic in r.sample(["colour", "shape", "finish"], r.choice([1, 2, 3])):
            self.decision(topic, {"colour": COLOURS, "shape": SHAPES, "finish": FINISHES}[topic])
            if r.random() < 0.5:
                self.filler_turns(r.randint(1, 3))
        self.cut()

    def eval_block(self):
        r = self.r
        mk = self.by_role("Marketing Expert")
        best_low = r.random() < 0.5
        self.say(mk, f"so we rate each criterion on a scale from one to seven, {'one' if best_low else 'seven'} being the best.")
        self.ev(k="scale", best="1" if best_low else "7")
        crits = r.sample(CRIT_GENERIC + self.prod["crit"], r.choice([4, 5, 5, 6, 7]))
        for c in crits:
            self.say(mk, r.choice([f"next, {P(c)}.", f"okay, {P(c)}.", f"then {P(c)}, what do we think?"]))
            s = r.randint(1, 7)
            for _ in range(r.choice([0, 1, 2])):
                q = r.choice(self.others(mk))
                self.say(q, f"I'd say {P(words(r.randint(1, 7)))}.")
            if r.random() < 0.3:
                s0 = r.choice([x for x in range(1, 8) if x != s])
                self.say(mk, f"so {P(words(s0))} for {P(c)}, no wait, let's make that {P(words(s))}.")
                self.ev(k="score", c=c, v=s0)
            else:
                self.say(mk, r.choice([f"so that's a {P(words(s))} for {P(c)}.", f"okay, writing down {P(words(s))} for {P(c)}."]))
            self.ev(k="score", c=c, v=s)
            if r.random() < 0.25:
                self.filler_turns(1)
        if r.random() < 0.5:
            sc = {}
            for e in self.events:
                if e["k"] == "score":
                    sc[e["c"]] = e["v"]
            avg = round(sum(sc.values()) / len(sc), 2)
            digs = f"{avg:.2f}".split(".")
            spoken = f"{words(int(digs[0]))} point {ONES[int(digs[1][0])]} {ONES[int(digs[1][1])]}"
            self.say(self.pm, f"so on average that's about {P(spoken)}.")
        self.cut()

    def cost_block(self):
        r, pm = self.r, self.pm
        ind = self.by_role("Industrial Designer")
        lim = getattr(self, "fin_lim", None)
        if lim is None:
            lim = r.choice([10, 12.5, 15, 20, 30, 45])
            if "cost_limit" not in self.absent:
                self.say(pm, f"remember, the production cost limit is {P(self.money(lim))}.")
                self.ev(k="fin", key="cost_limit", v=lim)
        over = r.random() < 0.7
        c1 = round(lim + (r.choice([0.5, 1, 1.5, 2, 3.4, 4.2]) if over else -r.choice([0.3, 0.6, 1.1, 2])), 2)
        self.say(ind, f"I put everything in the spreadsheet and the total comes to {P(self.money(c1))}.")
        self.ev(k="cost", v=c1)
        c = c1
        if over:
            self.say(pm, "hmm, that's over budget, we need to cut something.")
            for _ in range(r.choice([1, 2])):
                if r.random() < 0.5 or self.feature_flip(only_drop=True) is False:
                    self.component_change()
            c = round(lim - r.choice([0, 0.2, 0.5, 0.8, 1.3]) if r.random() < 0.8 else lim + r.choice([0.3, 0.6]), 2)
            if float(c).is_integer():
                c = int(c)
            self.say(ind, f"okay, with those changes we're at {P(self.money(c))} now.")
            self.ev(k="cost", v=c)
        ok = c <= lim
        self.say(pm, "so we're within budget, good." if ok else "so we're still over budget, but let's accept that for now.")
        self.ev(k="within_budget", v=ok)
        self.cut()

    def closing(self):
        r, pm = self.r, self.pm
        self.say(pm, r.choice(["okay, let's wrap up.", "right, we're almost out of time.", "so, to close."]))
        n = r.choice([2, 3, 3, 4, 5])
        ppl = [p for p in self.people]
        r.shuffle(ppl)
        acts = []
        for i in range(n):
            p = ppl[i % len(ppl)]
            pool = [t for t in TASKS[p["role"]] if t not in acts]
            t = r.choice(pool)
            acts.append(t)
            due = r.choice(DUES + [None, None])
            dtxt = "" if due is None else r.choice([f", by {P(due)}", f" before {P(due)}"]) if due != "next meeting" else " for the " + P(due)
            self.say(pm, r.choice([f"{P(p['name'])}, you'll {P(t)}{dtxt}.", f"{P(p['name'])}, can you {P(t)}{dtxt}?"]))
            self.ev(k="action", task=t, who=p["name"], role=p["role"], label=p["idx"], due=due)
            self.say(p, r.choice(["sure.", "okay.", "yep, will do.", "fine."]))
            if r.random() < 0.25:
                q = r.choice([x for x in self.people if x is not p])
                self.say(pm, f"actually, {P(q['name'])}, can you take that one instead? {P(p['name'])} has enough to do.")
                self.say(q, "no problem.")
                self.ev(k="reassign", task=t, who=q["name"], role=q["role"], label=q["idx"])
        if "open_questions" not in self.absent:
            pool = OPENQ_GENERIC + self.prod["openq"]
            for q in r.sample(pool, r.choice([1, 2, 3])):
                self.say(pm, r.choice([f"one thing we still haven't decided is {P(q)}, let's leave that open for now.",
                                       f"we also need to sort out {P(q)} at some point, not today."]))
                self.ev(k="open_q", v=q)
                if r.random() < 0.5:
                    self.react(pm)
        if "next_meeting" not in self.absent:
            nm = r.choice(NEXT_MEETINGS)
            if r.random() < 0.3:
                nm0 = r.choice([x for x in NEXT_MEETINGS if x != nm])
                self.say(pm, f"the next meeting is {P(nm0)}, oh, sorry, no, it's {P(nm)}.")
                self.ev(k="next_meeting", v=nm0)
            else:
                self.say(pm, f"the next meeting is {P(nm)}.")
            self.ev(k="next_meeting", v=nm)
        self.say(pm, r.choice(["thanks everyone.", "okay, that's it, thanks.", "see you then."]))
        self.react(pm, 2)
        self.cut()

    # ---------- v3 blocks ----------
    def v3_research(self):
        """main concern, survey findings (with an optional correction), management requirements."""
        r, pm = self.r, self.pm
        mk = self.by_role("Marketing Expert")
        if mk is pm and len(self.people) > 1:
            mk = r.choice(self.others(pm))
        c, c2 = r.sample(CONCERNS, 2)
        self.say(mk, r.choice([f"so from the interviews, the main concern people have is that {P(c)}.",
                               f"the biggest complaint, and I think this is the main concern, is that {P(c)}."]))
        self.ev(k="concern", v=c, by=mk["name"], role=mk["role"])
        self.react(mk)
        if r.random() < 0.6:
            self.say(mk, f"a smaller thing, some people also said that {P(c2)}, but that's minor.")
        if r.random() < 0.85:
            self.say(mk, r.choice(["and a few numbers from the survey.", "some numbers from our survey now."]))
            for f in r.sample(SURVEY, r.choice([2, 3, 3, 4])):
                pct = r.choice(range(10, 95, 5))
                if r.random() < 0.25:
                    w = r.choice([x for x in range(10, 95, 5) if x != pct])
                    self.say(mk, f"{P(words(w))} percent said {P(f)}, no sorry, wrong line, {P(words(pct))} percent.")
                    self.ev(k="survey", f=f, v=w)
                else:
                    self.say(mk, r.choice([f"{P(words(pct))} percent said {P(f)}.", f"about {P(words(pct))} percent of them said {P(f)}."]))
                self.ev(k="survey", f=f, v=pct)
                if r.random() < 0.4:
                    self.react(mk)
        if r.random() < 0.8:
            reqs = r.sample(REQS, r.choice([2, 3, 3, 4]))
            self.say(pm, "management also sent a few requirements: " + "; ".join(P(x) for x in reqs[:-1]) + f"; and {P(reqs[-1])}.")
            for x in reqs:
                self.ev(k="req", v=x)
            self.react(pm)
        self.cut()

    def v3_late(self):
        """slogan discussion, requirement withdrawn, warranty with a unit conversion."""
        r, pm = self.r, self.pm
        reqs = [e["v"] for e in self.events if e["k"] == "req"]
        if len(reqs) >= 3 and r.random() < 0.4:
            x = r.choice(reqs)
            self.say(pm, f"oh, and the requirement that {P(x)} has been dropped by management, so forget that one.")
            self.ev(k="req_drop", v=x)
            self.react(pm)
        if r.random() < 0.8:
            s1, s2 = r.sample(TEAM_SLOGANS, 2)
            p1 = r.choice(self.people)
            p2 = r.choice(self.others(p1))
            self.say(p1, f"for our own slogan, what about {P(s1)}?")
            self.ev(k="slogan_prop", v=s1, by=p1["name"], role=p1["role"])
            self.say(p2, f"hmm, or {P(s2)}?")
            self.ev(k="slogan_prop", v=s2, by=p2["name"], role=p2["role"])
            self.react()
            fin = r.choice([s1, s2])
            self.say(pm, r.choice([f"okay, we go with {P(fin)} as the slogan.", f"let's agree on {P(fin)} then."]))
            self.ev(k="slogan", v=fin)
        if r.random() < 0.6:
            y = r.choice([1, 2, 3, 5])
            if r.random() < 0.3:
                y0 = r.choice([x for x in [1, 2, 3, 5] if x != y])
                self.say(pm, f"the warranty will be {P(words(y0))} year{'s' if y0 > 1 else ''}, sorry, I mean {P(words(y))} year{'s' if y > 1 else ''}.")
                self.ev(k="warranty", v=y0)
            else:
                self.say(pm, f"and the warranty will be {P(words(y))} year{'s' if y > 1 else ''}.")
            self.ev(k="warranty", v=y)
        self.cut()

    # ---------- filler ----------
    def small_talk(self):
        r = self.r
        if not self.small_left:
            return
        ex = self.small_left.pop()
        spk = r.sample(self.people, min(len(ex), len(self.people)))
        for i, t in enumerate(ex):
            self.say(spk[i % len(spk)], t)
            if r.random() < 0.3:
                self.say(r.choice(self.people), r.choice(["ha ha", "(laughs)", "yeah"]))

    def chatter(self):
        r = self.r
        for _ in range(20):
            noun = r.choice(self.prod["nouns"])
            k = r.random()
            if k < 0.3:
                t = f"{self.h()} {r.choice(PEOPLE)} {r.choice(OPIN)} {noun}{r.choice(TAILS)}."
            elif k < 0.5:
                t = f"the thing with {noun} is that {r.choice(CLAUSES)}{r.choice(TAILS)}."
            elif k < 0.65:
                t = f"{r.choice(PEOPLE)} {r.choice(['said', 'kept saying', 'told me', 'wrote'])} {r.choice(QUOTES)}, {r.choice(['especially about', 'mostly about', 'when it comes to', 'and also about'])} {noun}."
            elif k < 0.8:
                t = f"if you look at {noun}, {r.choice(CLAUSES)}."
            else:
                t = f"{self.h()}, {r.choice(STORIES).format(noun=noun)}."
            if t not in self.used_lines:
                break
        self.used_lines.add(t)
        return t

    def present(self, p, n):
        r = self.r
        for _ in range(n):
            if r.random() < 0.3:
                self.say(p, r.choice(PRES) + ". " + self.chatter() + " " + self.chatter())
            elif self.v3:     # no stray percentages: v3 survey fields are "findings reported with a percentage"
                self.say(p, self.chatter() + " " + self.chatter() + " " + r.choice(
                    ["that came up in the interviews a lot.", "anyway.", "so that's one thing to keep in mind."]))
            else:
                self.say(p, self.chatter() + " " + self.chatter() + " " + r.choice(
                    [f"about {words(r.randint(2, 9) * 10)} percent of {r.choice(PEOPLE)} said that.",
                     "that came up in the interviews a lot.", "anyway.", "so that's one thing to keep in mind."]))
            if r.random() < 0.5:
                self.react(p)

    def filler_turns(self, n):
        r = self.r
        for _ in range(n):
            k = r.random()
            if k < 0.45:
                self.say(r.choice(self.people), self.chatter())
            elif k < 0.6:
                p = r.choice(self.people)
                dg = r.choice(DIGRESS).format(other=r.choice(OTHER_PRODUCTS), noun=r.choice(self.prod["nouns"])) + "."
                if r.random() < 0.5 and dg[:25] not in self.used_lines:
                    self.used_lines.add(dg[:25])
                    self.say(p, dg)
                    self.react(p)
                else:
                    self.say(p, r.choice(QWORDS).format(noun=r.choice(self.prod["nouns"]), people=r.choice(PEOPLE)))
                    for q in r.sample(self.others(p), min(len(self.others(p)), r.choice([1, 2]))):
                        self.say(q, r.choice(ANSW) + (" " + self.chatter() if r.random() < 0.5 else ""))
            elif k < 0.68 and self.small_left:
                self.small_talk()
            else:
                a, b = r.sample(self.people, 2)
                self.say(a, r.choice(["so we could", "I was going to say", "but if we", "wait, so"]))
                self.say(b, r.choice(["sorry, go ahead.", "no, you go.", "sorry."]))
                self.say(a, self.chatter())

    def filler_block(self):
        r = self.r
        k = r.random()
        if k < 0.5:
            self.present(r.choice(self.people), r.randint(2, 6))
        else:
            self.filler_turns(r.randint(3, 8))
        seg = self.cur_seg
        self.cur_seg = []
        return seg

    # ---------- build ----------
    def build(self, target_tokens):
        r = self.r
        self.casing = {"spk_ts": r.choices(["upper", "lower", "clean"], [0.5, 0.3, 0.2])[0],
                       "name_role": r.choices(["lower", "clean"], [0.25, 0.75])[0],
                       "letter": r.choice(["upper", "lower", "clean"]),
                       "hms_spk": r.choice(["lower", "clean", "upper"])}.get(self.style, "clean")
        if self.v3:
            self.casing = {"zoom": "clean", "minutes_transcript": r.choice(["clean", "clean", "lower"]),
                           "short_review": r.choice(["clean", "lower"])}[self.style]
        self.feat_used = set()
        self.used_lines = set()
        self.small_left = r.sample(SMALL, r.randint(2, 5))
        mt = self.mtype
        UI, MK, IND = (self.by_role(x) for x in ("User Interface Designer", "Marketing Expert", "Industrial Designer"))
        plan = {"kickoff": [("fin", 1.0), ("features", 0.9), ("trends", 0.6)],
                "functional": [("fin", 0.6), ("trends", 0.8), ("features", 1.0), ("look", 0.4)],
                "conceptual": [("components", 1.0), ("trends", 0.5), ("look", 0.9), ("features", 0.6)],
                "detailed": [("fin", 0.4), ("components", 0.8), ("look", 0.5), ("features", 0.6), ("eval", 1.0), ("cost", 0.9)]}[mt]
        blocks = [b for b, p in plan if r.random() < p]
        if "cost" in blocks and "components" not in blocks and "features" not in blocks:
            blocks.insert(0, "components")
        names = {"fin": ["project finances", "budget", "financial targets"], "trends": ["trend watching", "market research"],
                 "features": ["functional requirements", "user requirements", "feature ideas"],
                 "components": ["components design", "conceptual specification", "technical design"],
                 "look": ["look and feel", "design decisions"], "eval": ["evaluation criteria", "prototype evaluation"],
                 "cost": ["production costs", "financing"]}
        pres = {"fin": self.pm, "trends": MK, "features": r.choice([UI, MK]), "components": IND,
                "look": r.choice([UI, MK]), "eval": MK, "cost": r.choice([self.pm, IND])}
        items = [(r.choice(names[b]), pres[b]) for b in blocks] + [(r.choice(["action items", "closing", "next steps"]), self.pm)]
        self.opening()
        self.announce_agenda(items)
        if mt == "kickoff" and r.random() < 0.6:
            self.say(self.pm, "before we start, a little warm-up: everyone draws their favourite animal on the whiteboard.")
            for p in r.sample(self.others(self.pm), 2):
                self.say(p, f"okay, mine is a {r.choice(['cat', 'dolphin', 'owl', 'fox', 'horse', 'penguin', 'turtle'])}, because {r.choice(['they are independent', 'they are clever', 'they look calm', 'I had one as a kid'])}.")
                self.react(p, 2)
            self.cut()
        for i, b in enumerate(blocks):
            if self.v3 and i == min(1, len(blocks) - 1):
                self.v3_research()
            it, pr = items[i]
            self.take_up(i, it, pr)
            if pr is not self.pm and r.random() < 0.7:
                self.present(pr, r.randint(1, 3))
            if b == "fin":
                self.fin_block()
            elif b == "trends":
                self.trends_block()
            elif b == "features":
                self.features_block(r.choice([3, 4, 5, 6, 7]) if mt != "kickoff" else r.choice([2, 3, 4]))
            elif b == "components":
                self.components_block()
            elif b == "look":
                self.look_block()
            elif b == "eval":
                self.eval_block()
            elif b == "cost":
                self.cost_block()
            self.cut()
            # later corrections inside the meeting
            if r.random() < 0.35 and i > 0:
                ch = r.choice([self.fin_update, self.feature_flip, self.decision_change, self.component_change])
                ch()
                self.cut()
        if self.v3:
            if not blocks:
                self.v3_research()
            self.v3_late()
        self.take_up(len(blocks), items[-1][0], self.pm)
        self.closing()
        # ---- filler to reach target length ----
        core = self.segs
        out = [core[0]]
        est = self.est_tokens(core)
        gaps = len(core) - 1
        budget = max(0, target_tokens - est)
        w = [r.random() for _ in range(gaps)]
        sw = sum(w) or 1
        alloc = [budget * x / sw for x in w]
        for gi in range(gaps):
            got = 0
            while got < alloc[gi]:
                seg = self.filler_block()
                got += self.est_tokens([seg])
                out.append(seg)
            out.append(core[gi + 1])
        self.turns = [t for seg in out for t in seg]

    def est_tokens(self, segs):
        cpt = {"upper": 2.6, "lower": 3.9, "clean": 4.0}[self.casing]
        ov = {"spk_ts": 9, "name_role": 7, "letter": 3, "hms_spk": 14, "zoom": 12, "minutes_transcript": 10, "short_review": 4}[self.style]
        per = 80 if self.style == "hms_spk" else 160
        n = 0
        for seg in segs:
            for _, t, _ in seg:
                n += len(t) / cpt + ov * (1.2 + len(t) // per) * (1.4 if self.style == "hms_spk" else 1)
        return n

    # ---------- render ----------
    def tokens_disfl(self, text):
        r, rate = self.r, self.disfl
        toks = re.findall(r"\S*\x01[^\x02]*\x02\S*|\S+", text)
        out = []
        for t in toks:
            if "\x01" not in t and re.fullmatch(r"[A-Za-z']+", t):
                x = r.random()
                if x < rate:
                    out.append(r.choice(["um", "uh", "um", "uh", "you know", "like"]))
                elif x < rate * 1.2:
                    out.append(t)
                elif x < rate * 1.45 and len(t) > 3:
                    out.append(t[:r.choice([1, 2])])
            out.append(t)
        return out

    def render(self):
        r = self.r
        dev = self.style == "hms_spk"
        maxw = 14 if dev else r.choice([22, 30, 45])
        lines = []                         # (spk, text, tag)
        for spk, text, tag in self.turns:
            toks = self.tokens_disfl(text)
            # split long turns into consecutive lines (practice-like); dev: interleave backchannels / fragments
            frags, curf = [], []
            for t in toks:
                curf.append(t)
                end_sent = t.endswith((".", "?", "!"))
                if (len(curf) >= maxw and (end_sent or dev or len(curf) >= maxw * 2)) or (end_sent and len(curf) >= 8 and r.random() < 0.35):
                    frags.append(curf)
                    curf = []
            if curf:
                frags.append(curf)
            for fi, f in enumerate(frags):
                lines.append((spk, " ".join(f), tag if fi == 0 else None))
                if fi < len(frags) - 1 and r.random() < (0.45 if dev else 0.12):
                    o = r.choice([p["idx"] for p in self.people if p["idx"] != spk])
                    lines.append((o, r.choice(BC), None))
            if r.random() < (0.3 if dev else 0.15):
                o = r.choice([p["idx"] for p in self.people if p["idx"] != spk])
                lines.append((o, r.choice(BC), None))
        # casing / punctuation
        def tf(s):
            s = s.replace("\x01", "").replace("\x02", "")
            if self.casing != "clean":
                s = s.replace("(laughs)", "laugh")
                s = re.sub(r"[,.?!;:\"]", "", s)
                s = re.sub(r"\s+", " ", s).strip()
                s = s.upper() if self.casing == "upper" else s.lower()
            else:
                s = s[:1].upper() + s[1:]
            return s
        sec = r.uniform(0, 12)
        out = []
        self.agenda_ts = {}
        names = {p["idx"]: p for p in self.people}
        if self.v3:
            return self.render_v3(lines, tf, sec, names)
        for spk, text, tag in lines:
            s = tf(text)
            if not s:
                continue
            ts = int(sec)
            if self.style == "spk_ts":
                tss = f"{ts // 60}:{ts % 60:02d}"
                line = f"[{tss}] SPEAKER_{spk:02d}: {s}"
            elif self.style == "hms_spk":
                tss = f"{ts // 3600:02d}:{ts // 60 % 60:02d}:{ts % 60:02d}"
                line = f"({tss}) Speaker {spk + 1}: {s}"
            elif self.style == "name_role":
                tss = None
                p = names[spk]
                line = f"{p['name']} ({p['role']}): {s}"
            else:
                tss = None
                line = f"{'ABCDE'[spk]}: {s}"
            if tag and tag[0] == "agenda":
                self.agenda_ts[tag[1]] = tss
            out.append(line)
            nw = len(s.split())
            sec += nw * r.uniform(0.3, 0.45) + r.choice([0, 0, 0.5, 1, 1.5, 3]) * (0.3 if nw <= 2 else 1)
        for i, ts in self.agenda_ts.items():
            self.ev(k="agenda_ts", i=i, ts=ts)
        return "\n".join(out)

    def render_v3(self, lines, tf, sec, names):
        r, st = self.r, self.style
        if st == "zoom":
            disp = r.choice(["first", "full", "full"])
            hdr = r.choice(["zoom", "teams"])
        else:
            disp = "first"
        fmt = {"minutes_transcript": r.choice(["bracket", "paren"]), "short_review": r.choice(["plain", "upper"]), "zoom": None}[st]
        blocks = []                                   # zoom: consecutive lines of one speaker are one block
        for spk, text, tag in lines:
            s = tf(text)
            if not s:
                continue
            ts = int(sec)
            p = names[spk]
            nm = p["name"] if disp == "first" else f"{p['name']} {self.surname[p['name']]}"
            if st == "zoom":
                tss = f"{ts // 3600}:{ts // 60 % 60:02d}:{ts % 60:02d}" if hdr == "zoom" else f"{ts // 60}:{ts % 60:02d}"
                if blocks and blocks[-1][0] == spk and r.random() < 0.8 and not (tag and tag[0] == "agenda"):
                    blocks[-1][2].append(s)
                else:
                    blocks.append([spk, f"{nm}  {tss}" if hdr == "zoom" else f"{nm}   {tss}", [s]])
            elif st == "minutes_transcript":
                tss = f"{ts // 60:02d}:{ts % 60:02d}"
                blocks.append([spk, None, [f"[{tss}] {nm}: {s}" if fmt == "bracket" else f"{nm} ({tss}): {s}"]])
            else:
                tss = None
                blocks.append([spk, None, [f"{nm.upper() if fmt == 'upper' else nm}: {s}"]])
            if tag and tag[0] == "agenda":
                self.agenda_ts[tag[1]] = tss
            nw = len(s.split())
            sec += nw * r.uniform(0.3, 0.45) + r.choice([0, 0, 0.5, 1, 1.5, 3]) * (0.3 if nw <= 2 else 1)
        for i, ts in self.agenda_ts.items():
            self.ev(k="agenda_ts", i=i, ts=ts)
        if st == "zoom":
            body = "\n\n".join(h + "\n" + " ".join(t) for _, h, t in blocks)
            top = r.choice(["", f"{self.project} - {MEETING_TYPES[self.mtype]} - Transcript\n\n", "WEBVTT export (cleaned)\n\n",
                            f"Meeting recording transcript\n{self.company}\n\n"])
            return top + body
        body = "\n".join(t[0] for _, _, t in blocks)
        if st == "short_review":
            return r.choice(["", f"Design review - {self.project}\n\n", "Quick review call (audio transcript)\n\n"]) + body
        return self.minutes() + "\n\n" + r.choice(["RAW TRANSCRIPT", "--- Full transcript ---", "TRANSCRIPT (auto-generated)"]) + "\n" + body

    def minutes(self):
        """minutes header rendered from the FINAL replayed state (consistent with the transcript; partial coverage)."""
        r = self.r
        st = replay(self.events)
        out = [r.choice(["MINUTES", "Meeting minutes", "MINUTES OF MEETING"]) + f" - {st['meeting_type']} - {st['project']}"]
        if st["participants"]:
            out.append("Attendees: " + ", ".join(f"{n} ({rl})" for n, rl in st["participants"]))
        out.append("Agenda:")
        out += [f"  {i}. {a['item']}" for i, a in enumerate(st["agenda"], 1)]
        notes = []
        if st["dec_order"] and r.random() < 0.7:
            notes += [f"- {t}: {st['dec'][t]}" for t in st["dec_order"]]
        if st["comp_order"] and r.random() < 0.5:
            notes += [f"- {c}: {st['comp'][c]}" for c in st["comp_order"]]
        if notes:
            out.append(r.choice(["Key decisions (final):", "Decisions:"]))
            out += notes
        out.append(r.choice(["Action items and other details: see transcript below.", "Full details in the transcript below."]))
        return "\n".join(out)

    def label(self, idx):
        if self.style == "spk_ts":
            return f"SPEAKER_{idx:02d}"
        if self.style == "hms_spk":
            return f"Speaker {idx + 1}"
        if self.style == "letter":
            return "ABCDE"[idx]
        return None


# ----------------------------------------------------------------------------------------------------------------
# state replay -> final values
# ----------------------------------------------------------------------------------------------------------------
def replay(events):
    st = dict(fin={}, participants=[], agenda=[], feats=[], feat_by={}, feat_st={}, dec={}, dec_order=[],
              comp={}, comp_first={}, comp_order=[], scores={}, crit_order=[], costs=[], actions=[], openq=[],
              next_meeting=None, branding=None, within_budget=None, scale=None)
    for e in events:
        k = e["k"]
        if k in ("meeting_type", "company", "project", "product"):
            st[k] = e["v"]
        elif k == "participant":
            st["participants"].append((e["name"], e["role"]))
        elif k == "agenda_item":
            st["agenda"].append(dict(item=e["item"], presenter=e["presenter"], ts=None))
        elif k == "agenda_ts":
            st["agenda"][e["i"]]["ts"] = e["ts"]
        elif k == "fin":
            st["fin"][e["key"]] = e["v"]
        elif k == "feat_prop":
            if e["f"] not in st["feat_by"]:
                st["feats"].append(e["f"])
                st["feat_by"][e["f"]] = e["by"]
        elif k == "feat_status":
            st["feat_st"][e["f"]] = e["st"]
        elif k == "decision":
            if e["topic"] not in st["dec"]:
                st["dec_order"].append(e["topic"])
            st["dec"][e["topic"]] = e["v"]
        elif k == "comp":
            if e["cat"] not in st["comp"]:
                st["comp_order"].append(e["cat"])
                st["comp_first"][e["cat"]] = e["v"]
            st["comp"][e["cat"]] = e["v"]
        elif k == "scale":
            st["scale"] = e["best"]
        elif k == "score":
            if e["c"] not in st["scores"]:
                st["crit_order"].append(e["c"])
            st["scores"][e["c"]] = e["v"]
        elif k == "cost":
            st["costs"].append(e["v"])
        elif k == "within_budget":
            st["within_budget"] = e["v"]
        elif k == "action":
            st["actions"].append(dict(task=e["task"], who=e["who"], role=e["role"], label=e["label"], due=e["due"]))
        elif k == "reassign":
            for a in st["actions"]:
                if a["task"] == e["task"]:
                    a.update(who=e["who"], role=e["role"], label=e["label"])
        elif k == "open_q":
            st["openq"].append(e["v"])
        elif k == "next_meeting":
            st["next_meeting"] = e["v"]
        elif k == "branding":
            st["branding"] = (e["colour"], e["slogan"])
        elif k == "concern":
            st["concern"] = (e["v"], e["by"], e["role"])
        elif k == "survey":
            if e["f"] not in st.setdefault("survey", {}):
                st.setdefault("survey_order", []).append(e["f"])
            st["survey"][e["f"]] = e["v"]
        elif k == "req":
            st.setdefault("reqs", []).append(e["v"])
        elif k == "req_drop":
            st["reqs"] = [x for x in st["reqs"] if x != e["v"]]
        elif k == "slogan_prop":
            st.setdefault("slogan_by", {}).setdefault(e["v"], (e["by"], e["role"]))
        elif k == "slogan":
            st["slogan"] = e["v"]
        elif k == "warranty":
            st["warranty"] = e["v"]
    for e in events:
        if e["k"] == "feat_status" and e.get("why"):
            st.setdefault("why", {})[e["f"]] = e["why"]
    return st


# ----------------------------------------------------------------------------------------------------------------
# schema + GT
# ----------------------------------------------------------------------------------------------------------------
NULLS = " Use null if the meeting does not state it."


def camel(s):
    p = s.split("_")
    return p[0] + "".join(x[:1].upper() + x[1:] for x in p[1:])


def S(t, desc, nullable=False, enum=None):
    d = {"type": [t, "null"] if nullable else t, "description": desc + (NULLS if nullable else "")}
    if enum:
        d["enum"] = enum + ([None] if nullable else [])
    return d


def num(x):
    if x is None:
        return None
    return int(x) if float(x).is_integer() else round(float(x), 2)


class SchemaBuilder:
    def __init__(self, rng, m, st):
        self.r, self.m, self.st = rng, m, st
        self.ks = rng.choice(["snake", "snake", "camel"])
        self.list_rule = rng.choice(["empty", "null"])
        self.props, self.gt, self.qparts = {}, {}, []
        self.hard = False

    def k(self, *alts):
        key = self.r.choice(alts)
        return camel(key) if self.ks == "camel" else key

    def obj(self, props, desc=None):
        o = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
        if desc:
            o = {"type": "object", "description": desc, **{k: v for k, v in o.items() if k != "type"}}
        return o

    def arr(self, items, desc, value, empty_ok=True):
        """array field. empty list vs null follows self.list_rule (stated in the description)."""
        if self.list_rule == "empty" or not empty_ok:
            d = {"type": "array", "description": desc + (" Use an empty list if there are none." if empty_ok else ""), "items": items}
            return d, value
        d = {"type": ["array", "null"], "description": desc + " Use null if none are mentioned.", "items": items}
        return d, (value if value else None)

    def add(self, key, schema, val, q):
        self.props[key] = schema
        self.gt[key] = val
        if q:
            self.qparts.append(q)

    def ORDER(self, what="mentioned"):
        return self.r.choice([f" In the order {what}.", f" List them in the order they were {what} in the meeting.",
                              f" Keep the order in which they were {what}."])

    # ---- field families ----
    def f_meeting(self):
        r, st = self.r, self.st
        if r.random() < 0.5:
            mt_enum = r.random() < 0.4
            self.add(self.k("meeting_type", "meeting_title"),
                     S("string", "Which meeting of the project this is, as announced (e.g. 'kickoff meeting')." if not mt_enum else "The meeting type.",
                       enum=list(MEETING_TYPES.values()) if mt_enum else None), st["meeting_type"], "the meeting type")
            self.add(self.k("project_name", "project"), S("string", "Name of the project as spoken."), st["project"], "the project")
            if r.random() < 0.5:
                self.add(self.k("product", "product_type"), S("string", "The kind of product being designed, lowercase as spoken."), st["product"], None)
        else:
            self.hard = True
            props = {self.k("meeting_type"): S("string", "Which meeting this is, as announced."),
                     self.k("project_name"): S("string", "Project name as spoken."),
                     self.k("company"): S("string", "Company the team works for."),
                     self.k("product"): S("string", "Product being designed.")}
            keys = list(props)
            sub = r.sample(keys, r.choice([2, 3, 4]))
            props = {kk: props[kk] for kk in keys if kk in sub}
            vals = dict(zip(keys, [st["meeting_type"], st["project"], st["company"], st["product"]]))
            self.add(self.k("meeting", "project_info", "meeting_info"), self.obj(props), {kk: vals[kk] for kk in props},
                     "the project details")

    def f_participants(self):
        r, st, m = self.r, self.st, self.m
        self.hard = True
        with_label = m.label(0) is not None and r.random() < 0.35
        props = {self.k("name"): S("string", "First name as spoken."), self.k("role"): S("string", "Project role, e.g. 'Marketing Expert'.")}
        lab_by_name = {p["name"]: m.label(p["idx"]) for p in m.people}
        if with_label:
            props[self.k("speaker_label", "speaker_id")] = S("string", "The speaker label used in the transcript for this person.")
        vals = []
        for nm, rl in st["participants"]:
            v = dict(zip(props, [nm, rl] + ([lab_by_name[nm]] if with_label else [])))
            vals.append(v)
        sch, val = self.arr(self.obj(props), "All participants with their roles." + self.ORDER("introduced"), vals, empty_ok=False)
        self.add(self.k("participants", "team_members", "attendees"), sch, val, "who attended in which role")

    def f_pm(self):
        self.add(self.k("project_manager", "project_manager_name"), S("string", "First name of the project manager."),
                 self.m.pm["name"], None)

    def f_agenda(self):
        r, st = self.r, self.st
        self.hard = True
        has_ts = st["agenda"][0]["ts"] is not None and r.random() < 0.7
        props = {self.k("item", "topic", "item_description"): S("string", "Agenda item as announced (short phrase)."),
                 self.k("presenter", "presented_by"): S("string", "First name of the person presenting the item.")}
        if has_ts:
            props[self.k("start", "start_time", "timestamp_start")] = S("string", "Timestamp (exactly as written in the transcript) of the line where the item is taken up.")
        vals = []
        for a in st["agenda"]:
            vals.append(dict(zip(props, [a["item"], a["presenter"]] + ([a["ts"]] if has_ts else []))))
        sch, val = self.arr(self.obj(props), "Agenda items." + self.ORDER("announced"), vals, empty_ok=False)
        self.add(self.k("agenda", "agenda_items"), sch, val, "the agenda")

    def f_fin(self):
        r, st = self.r, self.st
        fin = st["fin"]
        self.hard = True
        cur = self.m.cur
        opts = [("selling_price", self.k("selling_price", "target_selling_price", "selling_price_per_unit"),
                 S("number", f"Target selling price per unit in {cur}, as a number.", True), num(fin.get("selling_price"))),
                ("cost_limit", self.k("production_cost_limit", "max_production_cost", "cost_target_per_unit"),
                 S("number", f"Maximum production cost per unit in {cur}, as a number.", True), num(fin.get("cost_limit"))),
                ("profit_target", self.k("profit_target_millions", "profit_target_million"),
                 S("number", f"Profit target in millions of {cur}, as a number (e.g. 50 for fifty million).", True), num(fin.get("profit_target"))),
                ("currency", self.k("currency"), S("string", "Currency the figures are given in, as spoken (plural, e.g. 'euros')."), cur),
                ("target_market", self.k("target_market", "market"), S("string", "Market the product will be sold on, as spoken.", True), fin.get("target_market"))]
        keep = [o for o in opts if o[0] in ("selling_price",)] + r.sample(opts[1:], r.choice([2, 3, 4]))
        keep = [o for o in opts if o in keep]
        props = {o[1]: o[2] for o in keep}
        self.add(self.k("financial_targets", "financials", "budget"), self.obj(props, r.choice([None, "Financial targets; use the final values if they were corrected."])),
                 {o[1]: o[3] for o in keep}, "the financial targets")

    def feat_lists(self):
        st = self.st
        acc = [f for f in st["feats"] if st["feat_st"].get(f) == "accepted"]
        rej = [f for f in st["feats"] if st["feat_st"].get(f) == "rejected"]
        return acc, rej

    def f_acc(self):
        acc, _ = self.feat_lists()
        sch, val = self.arr({"type": "string"}, self.r.choice(["Features finally agreed to be included, as short phrases as spoken.",
                                                               "Features accepted by the end of the meeting (final status)."]) + self.ORDER("first proposed"), acc)
        self.add(self.k("accepted_features", "agreed_features", "features_included"), sch, val, "the accepted features")

    def f_rej(self):
        _, rej = self.feat_lists()
        sch, val = self.arr({"type": "string"}, self.r.choice(["Features that were finally rejected or dropped, as spoken.",
                                                               "Features ruled out (final status at the end of the meeting)."]) + self.ORDER("first proposed"), rej)
        self.add(self.k("rejected_features", "dropped_features", "features_excluded"), sch, val, "the rejected features")

    def f_props(self):
        st, r = self.st, self.r
        self.hard = True
        props = {self.k("feature", "feature_name"): S("string", "Feature as spoken."),
                 self.k("proposed_by", "proposer"): S("string", "First name of the person who first proposed it."),
                 self.k("status", "final_status"): S("string", "Final status at the end of the meeting.", enum=["accepted", "rejected", "deferred"])}
        vals = [dict(zip(props, [f, st["feat_by"][f], st["feat_st"].get(f, "deferred")])) for f in st["feats"]]
        sch, val = self.arr(self.obj(props), "Every feature proposed during the meeting." + self.ORDER("first proposed"), vals)
        self.add(self.k("feature_proposals", "proposed_features"), sch, val, "the feature proposals with who proposed them and their outcome")

    def f_decisions(self):
        st = self.st
        topics = [t for t in st["dec_order"] if not (t == "target group" and "tg" in self.used)]
        self.hard = True
        props = {self.k("topic", "aspect"): S("string", "What the decision is about, as spoken (e.g. 'colour')."),
                 self.k("decision", "final_value", "choice"): S("string", "The final decided value (the last one agreed).")}
        vals = [dict(zip(props, [t, st["dec"][t]])) for t in topics]
        sch, val = self.arr(self.obj(props), "Design decisions." + self.ORDER("first discussed"), vals)
        self.add(self.k("design_decisions", "decisions"), sch, val, "the design decisions")

    def f_tg(self):
        self.used.add("tg")
        self.add(self.k("target_group", "target_audience"), S("string", "Target user group that was decided, as spoken.", True),
                 self.st["dec"].get("target group"), "the target group")

    def f_branding(self):
        self.hard = True
        b = self.st["branding"]
        props = {self.k("company_colour", "corporate_colour"): S("string", "Company colour that must appear on the product.", True),
                 self.k("slogan"): S("string", "Slogan that must appear, as spoken.", True)}
        self.add(self.k("corporate_branding", "branding"), self.obj(props), dict(zip(props, list(b) if b else [None, None])),
                 "the corporate branding requirements")

    def f_components(self):
        st = self.st
        self.hard = True
        props = {self.k("component", "part"): S("string", "Component, as spoken (e.g. 'case material')."),
                 self.k("choice", "final_choice", "selected_option"): S("string", "Final choice for it (after any change).")}
        vals = [dict(zip(props, [c, st["comp"][c]])) for c in st["comp_order"]]
        sch, val = self.arr(self.obj(props), "Components and the option finally chosen." + self.ORDER("first discussed"), vals)
        self.add(self.k("components", "component_choices"), sch, val, "the component choices")

    def f_changes(self):
        st = self.st
        self.hard = True
        props = {self.k("component", "feature"): S("string", "Component that was changed."),
                 self.k("original_choice", "original_spec"): S("string", "First choice that was agreed."),
                 self.k("final_choice", "revised_spec"): S("string", "Final choice after the change.")}
        vals = [dict(zip(props, [c, st["comp_first"][c], st["comp"][c]])) for c in st["comp_order"] if st["comp_first"][c] != st["comp"][c]]
        sch, val = self.arr(self.obj(props), "Components whose choice was changed during the meeting." + self.ORDER("first discussed"), vals)
        self.add(self.k("component_changes", "design_changes"), sch, val, "which component choices were changed")

    def f_materials(self):
        st = self.st
        mats = [st["comp"][c] for c in st["comp_order"] if "material" in c]
        sch, val = self.arr({"type": "string"}, "Final materials chosen (values of the material components)." + self.ORDER("first discussed"), mats)
        self.add(self.k("materials", "final_materials"), sch, val, "the materials")

    def f_eval(self):
        st, r = self.st, self.r
        self.hard = True
        cs = {self.k("criterion"): S("string", "Criterion as spoken."),
              self.k("score"): S("integer", "Final score agreed for the criterion (1-7).")}
        vals = [dict(zip(cs, [c, st["scores"][c]])) for c in st["crit_order"]]
        avg = round(sum(st["scores"].values()) / len(st["scores"]), 2)
        props = {self.k("criteria_scores", "scores"): {"type": "array", "description": "Each evaluation criterion with its final score." + self.ORDER("evaluated"),
                                                       "items": self.obj(cs)},
                 self.k("average_score"): S("number", "Mean of the final criterion scores, rounded to 2 decimals.")}
        val = dict(zip(props, [vals, avg]))
        if r.random() < 0.5:
            props[self.k("best_score")] = S("integer", "Which end of the 1-7 scale is best (1 or 7).")
            val[list(props)[-1]] = int(st["scale"])
        self.add(self.k("evaluation", "prototype_evaluation"), self.obj(props), val, "the evaluation scores")

    def f_cost(self):
        st = self.st
        self.hard = True
        cur = self.m.cur
        props = {self.k("initial_estimate", "initial_cost"): S("number", f"First total production cost estimate in {cur}, as a number."),
                 self.k("final_estimate", "final_cost"): S("number", f"Final production cost estimate in {cur} after changes, as a number."),
                 self.k("within_budget", "budget_met"): S("boolean", "Whether the final cost is within the budget, as concluded in the meeting.")}
        self.add(self.k("cost_assessment", "financial_assessment"), self.obj(props),
                 dict(zip(props, [num(st["costs"][0]), num(st["costs"][-1]), st["within_budget"]])), "the cost assessment")

    def f_actions(self):
        st, r, m = self.st, self.r, self.m
        self.hard = True
        fmt = r.choice(["name", "name", "role"] + (["label"] if m.label(0) is not None else []))
        adesc = {"name": "First name of the person responsible (after any re-assignment).",
                 "role": "Role of the person responsible, e.g. 'Industrial Designer' (after any re-assignment).",
                 "label": "Speaker label of the person responsible, exactly as in the transcript (after any re-assignment)."}[fmt]
        props = {self.k("task", "task_description"): S("string", "Task as spoken (short phrase)."),
                 self.k("assignee", "owner", "assigned_to"): S("string", adesc)}
        with_due = r.random() < 0.6
        if with_due:
            props[self.k("due", "deadline")] = S("string", "When it is due, as spoken (e.g. 'Friday').", True)
        vals = []
        for a in st["actions"]:
            who = {"name": a["who"], "role": a["role"], "label": m.label(a["label"])}[fmt]
            vals.append(dict(zip(props, [a["task"], who] + ([a["due"]] if with_due else []))))
        sch, val = self.arr(self.obj(props), "Action items assigned at the end of the meeting." + self.ORDER("assigned"), vals)
        self.add(self.k("action_items", "assigned_tasks", "next_steps"), sch, val, "the action items and who owns them")

    def f_openq(self):
        sch, val = self.arr({"type": "string"}, "Open questions / decisions explicitly left open, as short phrases." + self.ORDER("raised"), self.st["openq"])
        self.add(self.k("open_questions", "deferred_decisions"), sch, val, "what was left open")

    def f_next(self):
        self.add(self.k("next_meeting", "next_meeting_time"), S("string", "When the next meeting is, as spoken.", True),
                 self.st["next_meeting"], "when the next meeting is")

    # ---- v3 field families ----
    def who(self, name, role, what):
        """speaker-identity answer: name or role, as the description says."""
        if self.r.random() < 0.6:
            return S("string", f"First name of the person who {what}, as shown in the transcript."), name
        return S("string", f"Project role of the person who {what} (e.g. 'Industrial Designer')."), role

    def f_concern(self):
        c, by, role = self.st["concern"]
        if self.r.random() < 0.5:
            self.add(self.k("main_concern", "main_user_concern"), S("string", "The main concern users have, as the short phrase spoken in the meeting (not the minor ones)."),
                     c, "the main user concern")
        else:
            self.hard = True
            sch, v = self.who(by, role, "reported the main concern")
            props = {self.k("concern"): S("string", "The main concern users have, short phrase as spoken."), self.k("raised_by", "reported_by"): sch}
            self.add(self.k("main_concern", "user_concern"), self.obj(props), dict(zip(props, [c, v])), "the main user concern and who raised it")

    def f_survey(self):
        st = self.st
        self.hard = True
        props = {self.k("finding", "statement"): S("string", "What the respondents said, short phrase as spoken."),
                 self.k("percent", "share_percent"): S("number", "Share of respondents as a number of percent (e.g. 75 for seventy five percent); use the corrected figure if it was corrected.")}
        vals = [dict(zip(props, [f, st["survey"][f]])) for f in st["survey_order"]]
        sch, val = self.arr(self.obj(props), "Survey findings that were reported with a percentage in the meeting." + self.ORDER("reported"), vals)
        self.add(self.k("survey_findings", "survey_results"), sch, val, "the survey figures")

    def f_reqs(self):
        sch, val = self.arr({"type": "string"}, "Requirements from management that still apply at the end of the meeting (leave out any that were dropped), short phrases as spoken."
                            + self.ORDER("announced"), list(self.st.get("reqs", [])))
        self.add(self.k("management_requirements", "requirements"), sch, val, "the management requirements still in force")

    def f_rej_reasons(self):
        st = self.st
        self.hard = True
        _, rej = self.feat_lists()
        props = {self.k("feature"): S("string", "Feature as spoken."),
                 self.k("reason_for_rejection", "reason"): S("string", "Reason given when it was (last) rejected, short phrase as spoken.")}
        vals = [dict(zip(props, [f, st["why"][f]])) for f in rej]
        sch, val = self.arr(self.obj(props), "Features finally rejected, each with the reason given." + self.ORDER("first proposed"), vals)
        self.add(self.k("rejected_features_with_reasons", "rejections"), sch, val, "the rejected features and why")

    def f_slogan(self):
        st = self.st
        fin = st["slogan"]
        by, role = st["slogan_by"][fin]
        if self.r.random() < 0.4:
            self.add(self.k("agreed_slogan", "team_slogan"), S("string", "Slogan the team finally agreed on, as spoken.", True), fin, "the agreed slogan")
        else:
            self.hard = True
            sch, v = self.who(by, role, "first proposed the slogan that was agreed")
            props = {self.k("agreed_slogan", "slogan"): S("string", "Slogan the team finally agreed on, as spoken."), self.k("proposed_by", "suggested_by"): sch}
            self.add(self.k("slogan", "slogan_decision"), self.obj(props), dict(zip(props, [fin, v])), "the agreed slogan and who proposed it")

    def f_units(self):
        r, st, m = self.r, self.st, self.m
        fin = st["fin"]
        self.hard = True
        sub = "pence" if m.cur == "pounds" else "cents"
        opts = []
        if fin.get("selling_price") is not None:
            opts.append((self.k("selling_price_minor_units", f"selling_price_in_{sub}"),
                         S("integer", f"Final selling price per unit in {sub} of the {m.cur1} (e.g. 25 {m.cur} = 2500). Integer."), int(round(fin["selling_price"] * 100))))
        if fin.get("profit_target") is not None:
            opts.append((self.k("profit_target_full", "profit_target_absolute"),
                         S("number", f"Final profit target in {m.cur} as a full number, not in millions (e.g. 50000000 for fifty million)."), int(fin["profit_target"]) * 1000000))
        if fin.get("selling_price") is not None and fin.get("cost_limit") is not None:
            opts.append((self.k("unit_margin", "margin_per_unit"),
                         S("number", f"Final selling price minus final maximum production cost per unit, in {m.cur}, as a number rounded to 2 decimals."), num(round(fin["selling_price"] - fin["cost_limit"], 2))))
        if st.get("warranty") is not None:
            opts.append((self.k("warranty_months", "warranty_period_months"),
                         S("integer", "Final warranty period converted to months (e.g. two years = 24). Integer."), st["warranty"] * 12))
        if not opts:
            return
        keep = r.sample(opts, min(len(opts), r.choice([2, 3, 4])))
        props = {o[0]: o[1] for o in opts if o in keep}
        self.add(self.k("converted_figures", "figures_normalised"), self.obj(props), {o[0]: o[2] for o in opts if o in keep}, "key figures in the requested units")

    def f_proposer(self):
        r, st = self.r, self.st
        f = r.choice(st["feats"])
        sch, v = self.who(st["feat_by"][f], next(p["role"] for p in self.m.people if p["name"] == st["feat_by"][f]), f"first proposed the feature '{f}'")
        self.add(self.k("feature_proposer", "proposed_by"), sch, v, f"who proposed {f}")

    def build(self):
        r, st = self.r, self.st
        self.used = set()
        fam = []
        if st["feats"]:
            fam += r.sample([self.f_acc, self.f_rej, self.f_props], r.choice([1, 2, 2, 3]))
        if st["fin"]:
            fam.append(self.f_fin)
        if st["dec_order"]:
            if "target group" in st["dec"] and r.random() < 0.4:
                fam.append(self.f_tg)
            fam.append(self.f_decisions)
        elif r.random() < 0.3:
            fam.append(self.f_tg)
        if st["comp_order"]:
            fam += r.sample([self.f_components, self.f_changes, self.f_materials], r.choice([1, 2, 2]))
        if st["scores"]:
            fam.append(self.f_eval)
        if st["costs"]:
            fam.append(self.f_cost)
        must = [self.f_actions] if r.random() < 0.75 else []
        opt = [self.f_meeting, self.f_participants, self.f_agenda, self.f_pm, self.f_openq, self.f_next]
        if (st["branding"] or r.random() < 0.3) and not self.m.v3:
            opt.append(self.f_branding)
        if self.m.v3:
            v3 = []
            if st.get("concern"):
                v3.append(self.f_concern)
            if st.get("survey_order"):
                v3.append(self.f_survey)
            if "reqs" in st:
                v3.append(self.f_reqs)
            if any(st["feat_st"].get(f) == "rejected" for f in st["feats"]):
                v3.append(self.f_rej_reasons)
            if st.get("slogan"):
                v3.append(self.f_slogan)
            if st["fin"] or st.get("warranty") is not None:
                v3.append(self.f_units)
            if st["feats"]:
                v3.append(self.f_proposer)
            v3 = r.sample(v3, min(len(v3), r.choice([3, 4, 4, 5])))
            fam = [f for f in fam if r.random() < 0.6]
            must = must + v3
        r.shuffle(fam)
        fam = must + fam
        n_target = r.randint(6, 11)
        pool = opt[:]
        r.shuffle(pool)
        # make sure at least one absent fact surfaces most of the time
        nullish = [f for f in pool if (f == self.f_next and st["next_meeting"] is None) or (f == self.f_openq and not st["openq"])
                   or (f == self.f_branding and not st["branding"])]
        if nullish and r.random() < 0.8:
            fam.append(nullish[0])
            pool.remove(nullish[0])
        while len(fam) < n_target and pool:
            fam.append(pool.pop())
        fam = fam[:14]
        r.shuffle(fam)
        for f in fam:
            f()
        schema = {"type": "object", "properties": self.props, "required": list(self.props), "additionalProperties": False}
        return schema, self.gt


QUESTIONS_GENERIC = ["Read the meeting transcript and fill in the schema with the final outcomes.",
                     "Extract the meeting outcomes into the JSON schema. Where something was changed during the meeting, use the final value.",
                     "What was decided in this design meeting? Answer using the schema."]


def make_question(rng, parts):
    if rng.random() < 0.3 or not parts:
        return rng.choice(QUESTIONS_GENERIC)
    ps = parts[:]
    rng.shuffle(ps)
    ps = ps[:rng.choice([3, 4, 5, 6])]
    lst = ", ".join(ps[:-1]) + (", and " if len(ps) > 1 else "") + ps[-1]
    return rng.choice([f"Summarize the meeting's outcomes, including {lst}.",
                       f"Based on the discussion, what are {lst}?",
                       f"From this meeting transcript, extract {lst}. Use the final values where things were revised."])


STYLES_TRAIN = ["spk_ts", "spk_ts", "spk_ts", "name_role", "name_role", "letter", "letter"]
STYLE_DEV = "hms_spk"


def sample_target(rng, style=None):
    if style == "short_review":
        return rng.randint(4800, 7500)
    x = rng.random()
    if x < 0.4:
        return rng.randint(6000, 9000)
    if x < 0.75:
        return rng.randint(9000, 14000)
    return rng.randint(14000, 16500)


def gen_one(rng, split, idx, name, prompt_mix=0.3, styles=None):
    style = STYLE_DEV if split == "dev" else rng.choice(styles or STYLES_TRAIN)
    m = Meeting(rng, style)
    m.build(sample_target(rng, style))
    ctx = m.render()
    st = replay(m.events)
    sb = SchemaBuilder(rng, m, st)
    schema, gt = sb.build()
    q = make_question(rng, sb.qparts)
    if rng.random() >= prompt_mix:
        system, user = SYSTEM_PROMPT, user_message(ctx, q, schema)
    else:
        sysp, tmpl = rng.choice(PROMPT_VARIANTS[1:])
        system = sysp or SYSTEM_PROMPT
        user = tmpl.format(context=ctx, question=q, schema=json.dumps(schema, indent=2), schema_compact=json.dumps(schema))
    tags = {"src": name, "family": "meeting", "layout": f"meeting_{style}", "style": style, "modality": "audio",
            "meeting_type": m.mtype, "product": m.prod["name"], "casing": m.casing,
            "schema_cx": "hard" if sb.hard else "medium"}
    rec = {"id": f"{name}-{idx:05d}", "system": system, "user": user, "answer": json.dumps(gt, ensure_ascii=False),
           "tags": tags, "context": ctx, "question": q, "json_schema": schema, "ground_truth": gt}
    rec["_meeting"] = m
    return rec


def rec_rng(seed, split, i):
    return random.Random(f"meeting|{seed}|{split}|{i}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "dev"], default="train")
    ap.add_argument("--styles", default=",".join(STYLES_TRAIN + V3_STYLES),
                    help="comma list of train styles (default: all; old v1/v2 = spk_ts,spk_ts,spk_ts,name_role,name_role,letter,letter)")
    a = ap.parse_args()
    styles = [x for x in a.styles.split(",") if x]
    assert all(x in STYLES_TRAIN + V3_STYLES for x in styles), styles
    od = ROOT / "data" / ("pool" if a.split == "train" else "dev")
    od.mkdir(parents=True, exist_ok=True)
    with open(od / f"{a.out}.jsonl", "w") as f:
        for i in range(a.n):
            rec = gen_one(rec_rng(a.seed, a.split, i), a.split, i, a.out, styles=styles)
            rec.pop("_meeting")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {a.n} -> {od / (a.out + '.jsonl')}")


if __name__ == "__main__":
    main()
