import json, os, re, sys, collections
from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.ext import loopcontrols
D = '/tmp/claude-1000/s/798045351229/scratchpad/'
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'templates', 'ig_reference_calcs.jinja')).read() + "{{ ig_hints(content) }}"
tpl = env.from_string(src)
SYSTEM = None
def user_msg(r):
    sch = r['input']['json_schema']; sch = json.loads(sch) if isinstance(sch, str) else sch
    return (f"Context:\n{r['input']['context']}\n\nQuestion: {r['input']['question']}\n\n"
            f"Respond with JSON matching this schema:\n{json.dumps(sch, indent=2)}\n\nReturn ONLY the JSON object.\n\n"), sch
def leaves(s, gt, path=''):
    if isinstance(s, dict) and s.get('properties') and isinstance(gt, dict):
        for k, v in s['properties'].items():
            yield from leaves(v, gt.get(k), path + '.' + k)
    elif isinstance(s, dict) and 'description' in s:
        yield path, s['description'], gt
num = r'(-?[\d.]+)'
RULES = [
 (r'Number of debits of ([\d,]+) or more', lambda m: r'Number of debits of ' + re.escape(m.group(1)) + r' or more: ' + num),
 (r'Number of transactions \(debit or credit\) of ([\d,]+) or more', lambda m: r'of ' + re.escape(m.group(1)) + r' or more: ' + num),
 (r'Sum of all UPI debits', lambda m: r'Sum of all UPI debits[^:]*: ' + num),
 (r'Sum of all debits that are not UPI', lambda m: r'not UPI payments: ' + num),
 (r'Sum of all ATM', lambda m: r'Sum of all ATM withdrawals in the period: ' + num),
 (r'Sum of SMS', lambda m: r'Sum of SMS alert charges debited in the period: ' + num),
 (r'Sum of debits dated in the first', lambda m: r'first calendar month[^:]*: ' + num),
 (r'Sum of credits dated in the second', lambda m: r'second calendar month[^:]*: ' + num),
 (r'Closing balance minus', lambda m: r'Closing balance minus opening balance: ' + num),
 (r'Lowest running balance', lambda m: r'Lowest running balance after any transaction: ' + num),
 (r'Date of the transaction after which the balance was lowest', lambda m: r'balance was lowest: ([\d-]+)'),
 (r'Date of the single largest debit', lambda m: r'Single largest debit[^\n]*, dated ([\d-]+)'),
 (r'Amount of the single largest credit', lambda m: r'Single largest credit: ' + num),
 (r'Sum of all debits in the period', lambda m: r'Sum of all debits in the period: ' + num),
 (r'Sum of all credits in the period', lambda m: r'Sum of all credits in the period: ' + num),
 (r'Number of debit transactions', lambda m: r'Number of debit transactions: ' + num),
 (r'Number of credit transactions', lambda m: r'number of credit transactions: ' + num),
 (r'Value of the final order', lambda m: r'Value of the final order in INR[^:]*: ' + num),
 (r'Total saving from renegotiated', lambda m: r'Total saving from renegotiated unit prices[^:]*: ' + num),
 (r'Number of items cancelled', lambda m: r'Items cancelled during the thread: ' + num),
 (r'Number of billed line items', lambda m: r'Number of billed line items: ' + num),
 (r'Number of lines with a GST rate of 5% or less', lambda m: r'Number of lines with a GST rate of 5% or less: ' + num),
 (r'Sum of the taxable values of lines with a GST rate of 5% or less', lambda m: r'Sum of the taxable values of lines with a GST rate of 5% or less: ' + num),
 (r'Sum of the taxable values of the lines with the highest', lambda m: r'at that rate: ' + num),
 (r'Number of lines with a taxable value of ([\d,]+) or more', lambda m: r'taxable value of ' + re.escape(m.group(1)) + r' or more: ' + num),
 (r'Total GST on lines taxed at (\d+)%', lambda m: r'(?:Total GST on lines taxed at|;) at ' + m.group(1) + r'%: ' + num if m.group(1) != '18' else r'Total GST on lines taxed at 18%: ' + num),
 (r'Taxable value of the smallest line', lambda m: r'Taxable value of the smallest line: ' + num),
 (r'Total discount given', lambda m: r'Total discount given[^:]*: ' + num),
 (r'Total GST across all lines', lambda m: r'Sum of line GST amounts: ' + num),
]
stats = collections.defaultdict(lambda: [0, 0, 0, 0])  # n, hint_present, hint_right, model_right
bad = collections.defaultdict(list)
files = sys.argv[1:] or [D + 'e391/response_model_image.jsonl']
for fn in files:
  for l in open(fn):
    r = json.loads(l)
    if 'input' not in r:
        r = {'input': {'context': r['context'], 'question': r['question'], 'json_schema': r['json_schema']},
             'output': {'ground_truth': r['ground_truth'], 'candidate_response': None},
             'metadata': {'record_id': r['id'], 'layout': str(r.get('tags', {}).get('layout')), 'source_category': r['id'].split('_')[0]}}
    um, sch = user_msg(r)
    h = tpl.render(content=um)
    gt = r['output']['ground_truth']; gt = json.loads(gt) if isinstance(gt, str) else gt
    cand = r['output'].get('candidate_response'); 
    try: cand = json.loads(cand) if isinstance(cand, str) else cand
    except Exception: cand = {}
    cl = {p: v for p, _, v in leaves(sch, cand or {})}
    for p, d, v in leaves(sch, gt):
        for pat, mk in RULES:
            m = re.search(pat, d)
            if m:
                key = (r['metadata']['source_category'], pat[:45])
                s = stats[key]; s[0] += 1
                hm = re.search(mk(m), h)
                mv = cl.get(p)
                def eq(a, b):
                    try: return abs(float(a) - float(b)) < 0.006
                    except Exception: return str(a) == str(b)
                if mv is not None and eq(mv, v): s[3] += 1
                if hm:
                    s[1] += 1
                    if eq(hm.group(1), v): s[2] += 1
                    else: bad[key].append((r['metadata']['record_id'], r['metadata']['layout'], v, hm.group(1)))
                else:
                    bad[key].append((r['metadata']['record_id'], r['metadata']['layout'], v, None))
                break
print(f"{'field':60s} n  hint  hint_ok  model_ok")
T = [0, 0, 0, 0]
for k, s in sorted(stats.items()):
    print(f"{str(k):60s} {s[0]:3d} {s[1]:4d} {s[2]:6d} {s[3]:6d}")
    T = [a + b for a, b in zip(T, s)]
print('TOTAL', T)
if '-v' in sys.argv[0:1] or True:
    for k, v in bad.items():
        print(k, v[:4])
