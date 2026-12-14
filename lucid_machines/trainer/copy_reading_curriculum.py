"""100% original programmatic cognitive copy, multi-hop, abstention, and TIR curriculum."""

from __future__ import annotations

import random
from typing import Any

_STATIONS = [
    "Helios", "Aether", "Vesper", "Boreal", "Kestrel", "Ceres", "Orion", "Tethys",
    "Valkyrie", "Zephyr", "Cobalt", "Draco", "Hyperion", "Solstice", "Nadir", "Meridian",
]
_CITIES = [
    "Oslo", "Zurich", "Reykjavik", "Tallinn", "Kyoto", "Montreal", "Graz", "Bergen",
    "Bilbao", "Delft", "Turku", "Geneva", "Brno", "Sendai", "Halifax", "Gdansk",
]
_MATERIALS = [
    "niobium", "hafnium", "gallium", "beryllium", "tungsten", "titanium", "vanadium",
    "zirconium", "graphene", "silicate", "tantalum", "indium", "scandium", "germanium",
]
_ORGS = [
    "Nordic Grid Labs", "Cascade Telemetry", "Boreal Foundry", "Kestrel Systems",
    "Helios Optics", "Vesper Dynamics", "Ceres Robotics", "Solstice Instruments",
]
_NAMES = ["Aarav", "Maya", "Kiran", "Elena", "Rohan", "Sora", "Nadia", "Liam", "Tarek", "Zoe"]
_PROJECTS = ["Kestrel-4", "Triune", "Atlas-V5", "Pulse-9", "Beacon-2", "Drift-8", "Nautilus"]
_ABSTAIN_MSG = "I cannot verify that from the provided context."

_DIST_TEMPLATES = (
    (
        "Supporting Record: {ent} is located in {city}, specializes in {mat}, and has priority code {code}.\n"
        "Distractor Note: Stale {alt} in {city2} ({mat2}, code {code2}) should be ignored.\n"
        "Question: Which city hosts {ent}?",
        "{city}",
    ),
    (
        "Primary Spec Sheet:\n- Node: {ent}\n- Host City: {city}\n- Core Material: {mat}\n- Auth Tag: {code}\n"
        "Archived Mirror (Deprecated): {alt} at {city2} handled {mat2} under {code2}.\n"
        "Question: What material does {ent} specialize in?",
        "{mat}",
    ),
    (
        "[Active Log] Facility={ent} | Region={city} | Stock={mat} | Serial={code}\n"
        "[Inactive Log] Facility={alt} | Region={city2} | Stock={mat2} | Serial={code2}\n"
        "Extract the exact serial/priority code for active facility {ent}.",
        "{code}",
    ),
    (
        "Field Memo: Team {ent} operates from {city} using {mat} substrates (ID {code}). "
        "Do not confuse it with legacy {alt} in {city2} ({code2}).\n"
        "Where does Team {ent} operate from?",
        "{city}",
    ),
)

_ITEMS = ["notebooks", "sensors", "batteries", "cartridges", "routers", "monitors", "boards", "cables"]


def _make_copy_distractor(rng: random.Random) -> dict[str, Any]:
    s1, s2 = rng.sample(_STATIONS, 2)
    suffix_a = rng.randint(2, 99)
    suffix_b = rng.randint(10, 99)
    ent = f"Station {s1}-{suffix_a}"
    alt = f"Station {s1}-{suffix_a}-Alt" if rng.random() < 0.6 else f"Station {s2}-{suffix_b}"
    city, city2 = rng.sample(_CITIES, 2)
    mat, mat2 = rng.sample(_MATERIALS, 2)
    code = f"{rng.choice(['LX', 'QR', 'NV', 'TM'])}-{rng.randint(100, 999)}"
    code2 = f"{rng.choice(['AX', 'ZP', 'MK', 'DF'])}-{rng.randint(100, 999)}"
    tmpl_q, tmpl_a = rng.choice(_DIST_TEMPLATES)
    prompt = tmpl_q.format(ent=ent, alt=alt, city=city, city2=city2, mat=mat, mat2=mat2, code=code, code2=code2)
    ans = tmpl_a.format(city=city, mat=mat, code=code)
    return {
        "source": "lucid_copy_distractor",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
    }


def _make_copy_multihop(rng: random.Random) -> dict[str, Any]:
    u1, u2 = rng.sample(_STATIONS, 2)
    unit = f"Module {u1}-{rng.randint(1, 50)}"
    alt_unit = f"Module {u2}-{rng.randint(51, 99)}"
    org1, org2 = rng.sample(_ORGS, 2)
    city1, city2 = rng.sample(_CITIES, 2)
    mat1, mat2 = rng.sample(_MATERIALS, 2)
    if rng.random() < 0.5:
        prompt = (
            f"Context:\n"
            f"1. {unit} is operated by {org1}.\n"
            f"2. {alt_unit} is operated by {org2}.\n"
            f"3. {org1} is headquartered in {city1}.\n"
            f"4. {org2} is headquartered in {city2}.\n"
            f"Question: In which city is the operator of {unit} headquartered?"
        )
        ans = city1
    else:
        prompt = (
            f"Directory:\n"
            f"- {unit} -> supplier: {org1}\n"
            f"- {alt_unit} -> supplier: {org2}\n"
            f"- {org1} produces {mat1}\n"
            f"- {org2} produces {mat2}\n"
            f"Question: Which material does the supplier of {unit} produce?"
        )
        ans = mat1
    return {
        "source": "lucid_copy_multihop",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
    }


def _make_copy_abstain(rng: random.Random) -> dict[str, Any]:
    s1, s2 = rng.sample(_STATIONS, 2)
    ent = f"Station {s1}-{rng.randint(1, 99)}"
    other = f"Station {s2}-{rng.randint(10, 99)}"
    city, _ = rng.sample(_CITIES, 2)
    mat = rng.choice(_MATERIALS)
    kind = rng.choice(["missing_entity", "missing_field"])
    if kind == "missing_entity":
        prompt = (
            f"Context: {other} is located in {city} and stores {mat}.\n"
            f"Question: Which city hosts {ent}? If the context does not specify, say so."
        )
    else:
        prompt = (
            f"Context: {ent} is located in {city} and specializes in {mat}.\n"
            f"Question: What is the annual budget of {ent} in USD? Only answer from the context."
        )
    return {
        "source": "lucid_copy_abstain",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": _ABSTAIN_MSG},
        ],
    }


def _make_calc_copy_tir(rng: random.Random) -> dict[str, Any]:
    prob_type = rng.choice(["mul_add", "mul_only", "discount", "rate_time", "rect_area"])
    if prob_type == "mul_only":
        qty = rng.randint(3, 25)
        price = rng.randint(4, 48)
        item = rng.choice(_ITEMS)
        total = qty * price
        prompt = (
            f"If I buy {qty} {item} at ${price} each, what is the total cost? "
            "Use <calc>...</calc> if helpful and put your final answer in \\boxed{...}."
        )
        ans = f"Multiply the quantity by the unit price: <calc>{qty} * {price}</calc><result>{total}</result>. The total is \\boxed{{{total}}}."
    elif prob_type == "mul_add":
        qty = rng.randint(2, 18)
        price = rng.randint(5, 35)
        fee = rng.randint(3, 25)
        item = rng.choice(_ITEMS)
        total = qty * price + fee
        prompt = (
            f"A lab buys {qty} {item} at ${price} each plus a ${fee} shipping fee. "
            "Calculate the total and give \\boxed{...}."
        )
        ans = f"Compute the subtotal plus shipping: <calc>{qty} * {price} + {fee}</calc><result>{total}</result>. Total cost is \\boxed{{{total}}}."
    elif prob_type == "discount":
        base = rng.choice([40, 50, 60, 80, 100, 120, 150, 200])
        pct = rng.choice([10, 15, 20, 25, 30, 50])
        final_p = int(round(base * (100 - pct) / 100))
        prompt = f"A component costs ${base} and is discounted by {pct}%. What is the sale price? Put final answer in \\boxed{{...}}."
        ans = f"Subtract {pct}% of {base}: <calc>{base} - {base} * {pct} // 100</calc><result>{final_p}</result>. Sale price: \\boxed{{{final_p}}}."
    elif prob_type == "rate_time":
        speed = rng.randint(30, 120)
        hours = rng.randint(2, 9)
        dist = speed * hours
        prompt = f"A rover moves at {speed} km/h for {hours} hours. How many km does it travel? Show \\boxed{{...}}."
        ans = f"Distance equals speed times time: <calc>{speed} * {hours}</calc><result>{dist}</result>. Distance: \\boxed{{{dist}}}."
    else:
        w = rng.randint(5, 35)
        h = rng.randint(4, 28)
        area = w * h
        prompt = f"A server tile measures {w} cm by {h} cm. What is its area in square cm? Give \\boxed{{...}}."
        ans = f"Area = width * height: <calc>{w} * {h}</calc><result>{area}</result>. Area is \\boxed{{{area}}}."
    return {
        "source": "lucid_calc_copy_tir",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
    }


def _make_python_copy_tir(rng: random.Random) -> dict[str, Any]:
    task_kind = rng.choice(
        ["is_prime", "factorial", "fibonacci", "sum_evens", "is_palindrome", "gcd", "word_count", "clamp_val"]
    )
    if task_kind == "is_prime":
        fn = rng.choice(["is_prime", "check_prime", "prime_flag"])
        arg = rng.choice(["n", "num", "x"])
        prompt = f"Write a Python function `{fn}({arg})` returning True iff integer {arg} >= 2 is prime, inside ```python ... ```."
        code = (
            f"def {fn}({arg}: int) -> bool:\n"
            f"    if {arg} < 2:\n"
            f"        return False\n"
            f"    for d in range(2, int({arg} ** 0.5) + 1):\n"
            f"        if {arg} % d == 0:\n"
            f"            return False\n"
            f"    return True"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}(17), {fn}(12))\n</python><result>True False</result>"
    elif task_kind == "factorial":
        fn = rng.choice(["factorial", "compute_fact", "fact_iter"])
        arg = rng.choice(["n", "k"])
        prompt = f"Implement `{fn}({arg})` in Python inside ```python ... ``` to return {arg}! iteratively."
        code = (
            f"def {fn}({arg}: int) -> int:\n"
            f"    res = 1\n"
            f"    for i in range(2, {arg} + 1):\n"
            f"        res *= i\n"
            f"    return res"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}(5))\n</python><result>120</result>"
    elif task_kind == "fibonacci":
        fn = rng.choice(["fib", "fibonacci", "nth_fib"])
        arg = rng.choice(["n", "idx"])
        prompt = f"Write `{fn}({arg})` returning the {arg}-th Fibonacci number (0-indexed) inside ```python ... ```."
        code = (
            f"def {fn}({arg}: int) -> int:\n"
            f"    a, b = 0, 1\n"
            f"    for _ in range({arg}):\n"
            f"        a, b = b, a + b\n"
            f"    return a"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}(7))\n</python><result>13</result>"
    elif task_kind == "sum_evens":
        fn = rng.choice(["sum_evens", "even_total", "add_even_nums"])
        arg = rng.choice(["nums", "values", "arr"])
        prompt = f"Write `{fn}({arg})` in ```python ... ``` returning the sum of all even integers in `{arg}`."
        code = (
            f"def {fn}({arg}: list[int]) -> int:\n"
            f"    return sum(v for v in {arg} if v % 2 == 0)"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}([1, 2, 3, 4]))\n</python><result>6</result>"
    elif task_kind == "is_palindrome":
        fn = rng.choice(["is_palindrome", "pal_check", "same_reversed"])
        arg = rng.choice(["text", "s", "word"])
        prompt = f"Write `{fn}({arg})` inside ```python ... ``` checking whether lowercase `{arg}` reads the same backwards."
        code = (
            f"def {fn}({arg}: str) -> bool:\n"
            f"    cleaned = {arg}.strip().lower()\n"
            f"    return cleaned == cleaned[::-1]"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}('radar'))\n</python><result>True</result>"
    elif task_kind == "gcd":
        fn = rng.choice(["gcd_euclid", "compute_gcd", "find_gcd"])
        prompt = f"Implement `{fn}(a, b)` using Euclid's algorithm inside ```python ... ```."
        code = (
            f"def {fn}(a: int, b: int) -> int:\n"
            f"    while b:\n"
            f"        a, b = b, a % b\n"
            f"    return abs(a)"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}(48, 18))\n</python><result>6</result>"
    elif task_kind == "word_count":
        fn = rng.choice(["count_words", "word_tally", "freq_map"])
        arg = rng.choice(["text", "line"])
        prompt = f"Write `{fn}({arg})` inside ```python ... ``` returning a dict mapping each word in `{arg}` to its count."
        code = (
            f"def {fn}({arg}: str) -> dict[str, int]:\n"
            f"    counts: dict[str, int] = {{}}\n"
            f"    for w in {arg}.split():\n"
            f"        counts[w] = counts.get(w, 0) + 1\n"
            f"    return counts"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}('a b a'))\n</python><result>{{'a': 2, 'b': 1}}</result>"
    else:
        fn = rng.choice(["clamp_val", "clip_range", "bound_num"])
        lo, hi = sorted(rng.sample(range(-10, 50), 2))
        prompt = f"Write `{fn}(x, lo={lo}, hi={hi})` inside ```python ... ``` clamping `x` into `[lo, hi]`."
        code = (
            f"def {fn}(x: float, lo: float = {lo}, hi: float = {hi}) -> float:\n"
            f"    return max(lo, min(hi, x))"
        )
        ans = f"```python\n{code}\n```\n<python>\n{code}\nprint({fn}({hi + 5}))\n</python><result>{hi}</result>"
    return {
        "source": "lucid_python_copy_tir",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
    }


def _make_multiturn_memory(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice(["identity", "user_facts", "bullet_format", "math_verify_bullets"])
    if kind == "identity":
        prompt = rng.choice(
            [
                "Hey! Who are you?",
                "Introduce yourself briefly.",
                "What model are you and who built you?",
            ]
        )
        return {
            "source": "lucid_multiturn_memory",
            "messages": [
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": (
                        "I am Junkie, an open-book looped reasoning AI assistant built by Lucid Machines "
                        "to read provided context accurately, verify math and Python step by step, and respond concisely."
                    ),
                },
            ],
        }
    if kind == "math_verify_bullets":
        return {
            "source": "lucid_multiturn_memory",
            "messages": [
                {
                    "role": "user",
                    "content": "Give me exactly 2 short bullet points on why math verification helps reasoning.",
                },
                {
                    "role": "assistant",
                    "content": (
                        "- Catches arithmetic and algebra slips before they corrupt downstream steps.\n"
                        "- Keeps final answers grounded in checked calculations rather than guesswork."
                    ),
                },
            ],
        }
    name = rng.choice(_NAMES)
    proj = rng.choice(_PROJECTS)
    city = rng.choice(_CITIES)
    if kind == "user_facts":
        return {
            "source": "lucid_multiturn_memory",
            "messages": [
                {"role": "user", "content": f"Hi, I'm {name} and I'm working on Project {proj} in {city}."},
                {"role": "assistant", "content": f"Nice to meet you, {name}. I've noted Project {proj} in {city}."},
                {"role": "user", "content": "What was my name and which project did I mention?"},
                {"role": "assistant", "content": f"Your name is {name}, and you mentioned Project {proj}."},
            ],
        }
    n_bul = rng.choice([2, 3])
    topic_opts = [
        (
            "caching key facts",
            [
                "Cuts repeated lookup latency on common facts.",
                "Reduces pressure on neural weights to memorize trivia.",
                "Improves consistency across repeated queries.",
            ],
        ),
        (
            "running unit tests",
            [
                "Verifies logic changes against known expected outputs.",
                "Catches regressions early before integration.",
                "Documents expected edge-case behavior in code.",
            ],
        ),
    ]
    topic, bullets = rng.choice(topic_opts)
    picked = "\n".join(f"- {b}" for b in bullets[:n_bul])
    return {
        "source": "lucid_multiturn_memory",
        "messages": [
            {"role": "user", "content": f"Give me exactly {n_bul} short bullet points on {topic}."},
            {"role": "assistant", "content": picked},
        ],
    }


def _make_tinygsm_python_solver(rng: random.Random) -> dict[str, Any]:
    """TinyGSM-style multi-step word & algebra solver emitting verified <python>def solve()...</python>."""
    scenario = rng.choice(["inventory_flow", "tiered_billing", "ratio_budget", "compound_yield", "linear_pair"])
    item = rng.choice(_ITEMS)
    org = rng.choice(_ORGS)
    name = rng.choice(_NAMES)

    if scenario == "inventory_flow":
        init_qty = rng.randint(40, 250)
        crates = rng.randint(3, 14)
        per_crate = rng.randint(12, 36)
        defective = rng.randint(4, 25)
        shipped = rng.randint(15, init_qty)
        ans_val = init_qty + crates * per_crate - defective - shipped
        prompt = (
            f"{org} starts the morning with {init_qty} {item}. They receive {crates} crates containing "
            f"{per_crate} {item} each, set aside {defective} defective units, and ship {shipped} units to a client. "
            f"How many usable {item} remain in stock? Solve with Python and put the final value in \\boxed{{...}}."
        )
        code = (
            "def solve():\n"
            f"    initial = {init_qty}\n"
            f"    received = {crates} * {per_crate}\n"
            f"    remaining = initial + received - {defective} - {shipped}\n"
            "    return remaining\n"
            "print(solve())"
        )
    elif scenario == "tiered_billing":
        base_hrs = rng.randint(20, 40)
        ot_hrs = rng.randint(4, 18)
        rate = rng.randint(18, 65)
        bonus = rng.randint(25, 150)
        tot_hrs = base_hrs + ot_hrs
        ans_val = base_hrs * rate + ot_hrs * (rate * 2) + bonus
        prompt = (
            f"{name} worked {tot_hrs} hours this week. The first {base_hrs} hours pay ${rate}/hour, "
            f"overtime hours pay double (${rate * 2}/hour), plus a flat ${bonus} completion bonus. "
            "Compute total pay using Python and return \\boxed{...}."
        )
        code = (
            "def solve():\n"
            f"    regular = {base_hrs} * {rate}\n"
            f"    overtime = ({tot_hrs} - {base_hrs}) * ({rate} * 2)\n"
            f"    return regular + overtime + {bonus}\n"
            "print(solve())"
        )
    elif scenario == "ratio_budget":
        unit_share = rng.randint(15, 85)
        r_a, r_b, r_c = rng.sample([2, 3, 4, 5, 7], 3)
        total_budget = unit_share * (r_a + r_b + r_c)
        ans_val = unit_share * (r_b + r_c)
        prompt = (
            f"A compute cluster grant of ${total_budget} is split among storage, GPU nodes, and networking "
            f"in the ratio {r_a}:{r_b}:{r_c}. How many dollars go to GPU nodes (the middle share) plus networking combined? "
            "Use Python and give \\boxed{...}."
        )
        code = (
            "def solve():\n"
            f"    total = {total_budget}\n"
            f"    parts = {r_a} + {r_b} + {r_c}\n"
            f"    per_part = total // parts\n"
            f"    return per_part * ({r_b} + {r_c})\n"
            "print(solve())"
        )
    elif scenario == "compound_yield":
        batches = rng.randint(4, 12)
        raw_per_batch = rng.randint(50, 160)
        pass_pct = rng.choice([75, 80, 85, 90, 95])
        pack_sz = rng.choice([4, 5, 8, 10])
        ans_val = ((batches * raw_per_batch * pass_pct) // 100) // pack_sz
        prompt = (
            f"A wafer line processes {batches} batches of {raw_per_batch} chips each. Exactly {pass_pct}% pass QA, "
            f"and passing chips are packed into boxes of {pack_sz}. How many full boxes are filled? "
            "Solve in Python and output \\boxed{...}."
        )
        code = (
            "def solve():\n"
            f"    total_raw = {batches} * {raw_per_batch}\n"
            f"    passed = (total_raw * {pass_pct}) // 100\n"
            f"    return passed // {pack_sz}\n"
            "print(solve())"
        )
    else:
        x_val = rng.randint(4, 28)
        y_val = rng.randint(3, 24)
        a1, b1 = rng.randint(2, 5), rng.randint(1, 4)
        c1 = a1 * x_val + b1 * y_val
        diff = x_val - y_val
        ans_val = 2 * x_val + y_val
        prompt = (
            f"Suppose {a1}*x + {b1}*y = {c1} and x - y = {diff}. "
            "Find the value of 2*x + y using Python and report \\boxed{...}."
        )
        code = (
            "def solve():\n"
            f"    # Substitute x = y + ({diff}) into {a1}*x + {b1}*y = {c1}\n"
            f"    y = ({c1} - {a1} * ({diff})) // ({a1} + {b1})\n"
            f"    x = y + ({diff})\n"
            "    return 2 * x + y\n"
            "print(solve())"
        )

    val_str = str(ans_val)
    ans = f"<python>\n{code}\n</python><result>{val_str}</result>\nTherefore, the answer is \\boxed{{{val_str}}}."
    return {
        "source": "lucid_python_copy_tir",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
    }


def _make_structured_data_python_tir(rng: random.Random) -> dict[str, Any]:
    """Real developer workflow: filter/aggregate JSON records or logs using verified Python execution."""
    import json

    cities = rng.sample(_CITIES, 4)
    rows = [
        {
            "node": f"{rng.choice(_STATIONS)}-{10 + i}",
            "region": cities[i],
            "latency_ms": rng.randint(8, 95),
            "active": bool(i % 2 == 0 or rng.random() < 0.6),
        }
        for i in range(4)
    ]
    rows[0]["active"] = True
    thr = rng.randint(35, 75)
    payload = json.dumps(rows)
    prompt = (
        f"Given this JSON telemetry list:\n{payload}\n"
        f"Compute the sum of `latency_ms` across all records where `active` is true and `latency_ms` <= {thr}. "
        "Verify with Python and return \\boxed{...}."
    )
    code = (
        f"records = {rows!r}\n"
        f"total = sum(r['latency_ms'] for r in records if r['active'] and r['latency_ms'] <= {thr})\n"
        "print(total)"
    )
    ans_val = sum(int(r["latency_ms"]) for r in rows if r["active"] and int(r["latency_ms"]) <= thr)
    val_str = str(ans_val)
    ans = f"<python>\n{code}\n</python><result>{val_str}</result>\nThe filtered latency sum is \\boxed{{{val_str}}}."
    return {
        "source": "lucid_python_copy_tir",
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": ans},
        ],
    }


def _generate_chunk_worker(args: tuple[int, int]) -> list[dict[str, Any]]:
    count, worker_seed = args
    rng = random.Random(int(worker_seed))
    makers = [
        (_make_copy_distractor, 0.20),
        (_make_copy_multihop, 0.14),
        (_make_copy_abstain, 0.08),
        (_make_calc_copy_tir, 0.14),
        (_make_python_copy_tir, 0.12),
        (_make_tinygsm_python_solver, 0.16),
        (_make_structured_data_python_tir, 0.08),
        (_make_multiturn_memory, 0.08),
    ]
    fns = [m[0] for m in makers]
    weights = [m[1] for m in makers]
    out: list[dict[str, Any]] = []
    for _ in range(max(1, int(count))):
        fn = rng.choices(fns, weights=weights, k=1)[0]
        out.append(fn(rng))
    return out


def generate_cognitive_copy_examples(
    n_examples: int = 10_000,
    *,
    seed: int = 2026,
    num_workers: int = 1,
) -> list[dict[str, Any]]:
    """Generate deterministic high-SNR copy, multi-hop, abstention, TinyGSM Python TIR, and multi-turn examples.

    Pass ``num_workers=0`` (auto ``os.cpu_count()``) or ``num_workers > 1`` to parallelize sandbox verification
    across all CPU cores/threads.
    """
    import concurrent.futures
    import os

    n = max(1, int(n_examples))
    eff_workers = (os.cpu_count() or 1) if int(num_workers) == 0 else max(1, int(num_workers))
    if eff_workers <= 1 or n < 512:
        rows = _generate_chunk_worker((n, int(seed)))
        random.Random(int(seed) + 1).shuffle(rows)
        return rows

    eff_workers = min(eff_workers, max(1, n // 256))
    base_chunk = n // eff_workers
    rem = n % eff_workers
    tasks = [
        (base_chunk + (1 if w_i < rem else 0), int(seed) + w_i * 10007)
        for w_i in range(eff_workers)
    ]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=eff_workers) as pool:
        for part in pool.map(_generate_chunk_worker, tasks):
            rows.extend(part)
    random.Random(int(seed) + 1).shuffle(rows)
    return rows


__all__ = ["generate_cognitive_copy_examples"]
