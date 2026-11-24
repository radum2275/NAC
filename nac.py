# NAC gala scheduler
#
# Fills the empty swimmer slots of a partially completed duty rota (Excel) using
# the swimmers entered for the gala (meet entry report, PDF).
#
# Hard constraints:
#   - a swimmer can only take a slot in a session where they have an event;
#   - a swimmer takes at most one slot for the whole gala (so a swimmer used in
#     one session is never used in the other);
#   - swimmers in SKIP_SWIMMERS are never assigned;
#   - swimmers already written in the rota are kept and count as used.
#
# Sibling constraint:
#   - default: at most one swimmer per family across the whole gala;
#   - with --allow-siblings: at most one swimmer per family *per session*, and
#     extra siblings are penalised so they are only used when needed.
#
# The problem is solved exactly as a min-cost max-flow:
#
#   source -> family -> swimmer -> (family, session) -> session -> sink
#
#   source->family:          capacity 1 at cost 0 (first member), plus
#                            capacity k-1 at SIBLING_PENALTY (only with --allow-siblings)
#   family->swimmer:         capacity 1                  (one job per swimmer)
#   swimmer->(family,sess):  capacity 1, only if the swimmer has an event in sess
#   (family,sess)->session:  capacity 1                  (one sibling per session)
#   session->sink:           capacity = number of empty slots in that session
#
# A small random jitter (seeded) on the swimmer edges picks a random rota among
# the optimal ones.

import argparse
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field

import openpyxl
from openpyxl.styles import Border, Font, PatternFill, Side
from openpyxl.utils import column_index_from_string, get_column_letter
from pypdf import PdfReader

SKIP_SWIMMERS = [
    "Asensio Brogan, Erin",
    "Asensio Brogan, Niall",
    "Martin, Kenny",
    "Martin, Maisie",
    "Byrne, Ribh",
    "Byrne, Fionn",
    "Marinescu, Ioachim",
    "Marinescu, Yohan",
    "O'Neill, Cian",
    "O'Neill, Daire",
    "Lynam, Daniel",
    "Staicu, Thea",
    "Tascon-Uriol, Jimena",
    "Travers, Cillian",
    "Travers, Grace",
    "Travers, Conall",
    "Lanigan, Sophie",
    "OConnor, Kaci",
    "Glushchenko, Sean",
    "Kearns, Charlie",
    "Khider, Lina",
    "Killeen, Keeva",
    "Mc Cormack, Sophie",
    "Meya, Avice",
    "Nikishkina, Anna",
    "O'Malley, Aaron",
    "O'Malley, Darragh",
    "von Wolffersdorf, Vanessa",
    "Vladulescu, Mihai",
]

SESSIONS = {
    "S1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    "S2": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36],
}

# Rota layout: role labels in column B, one column per session.
ROTA_ROLE_COLUMN = "B"
ROTA_SESSION_COLUMNS = {"S1": "C", "S2": "D"}
SESSION_LABELS = {"S1": "AM", "S2": "PM"}

# Where the reserves table is written (top-left cell; uses 3 columns).
RESERVES_COLUMN = "F"
RESERVES_ROW = 2

# Roles that must not be filled with swimmers (left empty).
EXCLUDE_ROLES = [
    "Results",
    "Backstroke Ledges",
]

# Roles that only exist in some sessions (left empty in the other sessions).
ROLE_SESSIONS = {
    "Takedown": ["S2"],
}

# Families are inferred from surnames. List explicit groups here (as
# "Last, First") to override that, e.g. siblings with different surnames, or a
# single swimmer whose surname clashes with an unrelated swimmer.
SIBLINGS: list[list[str]] = []

# Cost of each extra sibling (must exceed the total random jitter).
SIBLING_PENALTY = 1_000_000
MAX_JITTER = 1_000


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def _letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.casefold())


def normalize_key(last: str, first: str) -> tuple[str, str]:
    """Matching key: (surname, first given name), lowercase letters only.

    Handles `DONER, ENES TAHA`, `Mc Cormack`/`McCormack`, `OConnor`/`O'Connor`,
    `Glushchenko, Sean Nikolay`, etc.
    """
    first_tokens = first.split()
    return _letters(last), _letters(first_tokens[0] if first_tokens else "")


def key_from_name(name: str) -> tuple[str, str] | None:
    """Key for a `Last, First` string; None if it is not in that format."""
    if name.count(",") != 1:
        return None
    last, first = name.split(",")
    key = normalize_key(last, first)
    return key if all(key) else None


def _display(s: str) -> str:
    return s.title() if s.isupper() else s


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@dataclass
class Swimmer:
    key: tuple[str, str]
    name: str  # `Last, First`
    age: int
    events: set[int] = field(default_factory=set)
    family: str = ""

    def sessions(self) -> list[str]:
        return [s for s, evs in SESSIONS.items() if self.events & set(evs)]


SWIMMER_RE = re.compile(r"^([^#,][^,]*),\s*(.+?)\s*-?\s*\((\d+)\)\s*$")
EVENT_RE = re.compile(r"^#\s*(\d+)[A-Z]")


def parse_entries(filename: str) -> dict[tuple[str, str], Swimmer]:
    print(f"[NAC] Loading entry report from: {filename}")
    reader = PdfReader(filename)
    lines = "\n".join(p.extract_text() or "" for p in reader.pages).splitlines()

    swimmers: dict[tuple[str, str], Swimmer] = {}
    current = None
    for line in lines:
        line = line.strip()
        if m := EVENT_RE.match(line):
            if current is not None:
                current.events.add(int(m[1]))
        elif m := SWIMMER_RE.match(line):
            last, first, age = m[1].strip(), m[2].strip(), int(m[3])
            key = normalize_key(last, first)
            if key in swimmers:
                print(f"[NAC] WARNING: duplicate swimmer key {key} for {line!r}")
            name = f"{_display(last)}, {_display(first.split()[0])}"
            current = Swimmer(key=key, name=name, age=age, family=_letters(last))
            swimmers[key] = current
        else:
            current = None  # headers, page footers, summary

    # Explicit sibling groups override the surname-based families.
    for i, group in enumerate(SIBLINGS):
        for name in group:
            key = key_from_name(name)
            if key in swimmers:
                swimmers[key].family = f"group{i}"
            else:
                print(f"[NAC] WARNING: SIBLINGS entry not found in entries: {name}")

    print(f"[NAC] Swimmers entered: {len(swimmers)}")
    return swimmers


@dataclass
class Rota:
    workbook: openpyxl.Workbook
    sheet: str
    slots: dict[str, list[tuple[str, str]]]   # session -> [(cell, role)]
    fixed: dict[tuple[str, str], tuple[str, str]]  # swimmer key -> (session, cell)


def load_rota(filename: str, sheet: str, swimmers: dict) -> Rota:
    print(f"[NAC] Loading rota from: {filename} [{sheet}]")
    wb = openpyxl.load_workbook(filename)
    ws = wb[sheet]
    excluded = {r.casefold() for r in EXCLUDE_ROLES}
    role_sessions = {r.casefold(): set(s) for r, s in ROLE_SESSIONS.items()}

    slots: dict[str, list[tuple[str, str]]] = {s: [] for s in SESSIONS}
    fixed: dict[tuple[str, str], tuple[str, str]] = {}
    for row in range(1, ws.max_row + 1):
        role = ws[f"{ROTA_ROLE_COLUMN}{row}"].value
        role = str(role).strip() if role is not None else ""
        if not role:
            continue
        for session, col in ROTA_SESSION_COLUMNS.items():
            cell = f"{col}{row}"
            value = ws[cell].value
            value = str(value).strip() if value is not None else ""
            if not value:
                r = role.casefold()
                if r not in excluded and session in role_sessions.get(r, SESSIONS):
                    slots[session].append((cell, role))
                continue
            key = key_from_name(value)
            if key is None:
                continue  # adult volunteer (`First Last`) or placeholder
            if key not in swimmers:
                print(f"[NAC] WARNING: {cell} {value!r} looks like a swimmer but is not in the entries")
                continue
            if key in fixed:
                print(f"[NAC] WARNING: {value!r} already assigned at {fixed[key][1]}, again at {cell}")
            if session not in swimmers[key].sessions():
                print(f"[NAC] WARNING: {value!r} at {cell} has no event in {session}")
            fixed[key] = (session, cell)

    for session, cells in slots.items():
        print(f"[NAC] {session}: {len(cells)} empty slots")
    print(f"[NAC] Swimmers already in the rota: {len(fixed)}")
    return Rota(workbook=wb, sheet=sheet, slots=slots, fixed=fixed)


def build_pool(swimmers: dict, rota: Rota) -> list[Swimmer]:
    skip = set()
    for name in SKIP_SWIMMERS:
        key = key_from_name(name)
        if key not in swimmers:
            print(f"[NAC] Note: skipped swimmer not in the entries: {name}")
        skip.add(key)

    for key in rota.fixed:
        if key in skip:
            print(f"[NAC] WARNING: {swimmers[key].name} is in SKIP_SWIMMERS but already in the rota")

    pool = [s for k, s in swimmers.items()
            if k not in skip and k not in rota.fixed and s.sessions()]
    for session in SESSIONS:
        n = sum(session in s.sessions() for s in pool)
        print(f"[NAC] Eligible swimmers for {session}: {n}")
    return pool


# ---------------------------------------------------------------------------
# Min-cost max-flow (successive shortest paths, Bellman-Ford)
# ---------------------------------------------------------------------------

class MinCostFlow:
    def __init__(self):
        self.graph: dict = defaultdict(list)  # node -> [edge index]
        self.edges: list = []  # [to, capacity, cost, reverse edge index]

    def add_edge(self, u, v, cap: int, cost: int) -> int:
        self.graph[u].append(len(self.edges))
        self.edges.append([v, cap, cost, len(self.edges) + 1])
        self.graph[v].append(len(self.edges))
        self.edges.append([u, 0, -cost, len(self.edges) - 1])
        return len(self.edges) - 2

    def flow(self, e: int) -> int:
        return self.edges[self.edges[e][3]][1]

    def solve(self, source, sink) -> tuple[int, int]:
        total_flow, total_cost = 0, 0
        while True:
            dist = {source: 0}
            parent = {}
            for _ in range(len(self.graph)):
                updated = False
                for u in list(dist):
                    for e in self.graph[u]:
                        v, cap, cost, _ = self.edges[e]
                        if cap > 0 and dist[u] + cost < dist.get(v, float("inf")):
                            dist[v] = dist[u] + cost
                            parent[v] = e
                            updated = True
                if not updated:
                    break
            if sink not in dist:
                return total_flow, total_cost

            # Bottleneck along the path, then augment.
            path, v = [], sink
            while v != source:
                e = parent[v]
                path.append(e)
                v = self.edges[self.edges[e][3]][0]
            push = min(self.edges[e][1] for e in path)
            for e in path:
                self.edges[e][1] -= push
                self.edges[self.edges[e][3]][1] += push
            total_flow += push
            total_cost += push * dist[sink]


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------

def solve(pool: list[Swimmer], rota: Rota, swimmers: dict,
          allow_siblings: bool, rng: random.Random):
    """Return ({session: [Swimmer]}, number of extra siblings used)."""

    # Families / family-sessions already used by swimmers fixed in the rota.
    used_families = {swimmers[k].family for k in rota.fixed}
    used_family_sessions = {(swimmers[k].family, s) for k, (s, _) in rota.fixed.items()}

    families: dict[str, list[Swimmer]] = defaultdict(list)
    for s in pool:
        families[s.family].append(s)

    mcf = MinCostFlow()
    src, sink = "SOURCE", "SINK"
    for fam, members in families.items():
        free = 0 if fam in used_families else 1
        extra = len(members) - free if allow_siblings else 0
        if free:
            mcf.add_edge(src, ("F", fam), free, 0)
        if extra > 0:
            mcf.add_edge(src, ("F", fam), extra, SIBLING_PENALTY)
        for session in SESSIONS:
            if (fam, session) not in used_family_sessions:
                mcf.add_edge(("FS", fam, session), ("S", session), 1, 0)

    assign_edges = []
    for s in pool:
        mcf.add_edge(("F", s.family), ("W", s.key), 1, 0)
        for session in s.sessions():
            e = mcf.add_edge(("W", s.key), ("FS", s.family, session), 1, rng.randrange(MAX_JITTER))
            assign_edges.append((e, s, session))

    for session, cells in rota.slots.items():
        mcf.add_edge(("S", session), sink, len(cells), 0)

    _, cost = mcf.solve(src, sink)

    chosen: dict[str, list[Swimmer]] = {s: [] for s in SESSIONS}
    for e, swimmer, session in assign_edges:
        if mcf.flow(e):
            chosen[session].append(swimmer)
    return chosen, cost // SIBLING_PENALTY


def fill_rota(rota: Rota, chosen: dict, rng: random.Random) -> dict:
    """Write the chosen swimmers into the empty cells. Returns cell -> name."""
    ws = rota.workbook[rota.sheet]
    filled = {}
    for session, cells in rota.slots.items():
        names = [s.name for s in chosen[session]]
        rng.shuffle(names)
        for (cell, _), name in zip(cells, names):
            ws[cell] = name
            filled[cell] = name
    return filled


def rota_families(rota: Rota, chosen: dict, swimmers: dict) -> dict[str, list[str]]:
    """Family -> swimmers in the rota (fixed + new), as `Name (AM)` strings."""
    in_rota = defaultdict(list)
    for key, (session, _) in rota.fixed.items():
        in_rota[swimmers[key].family].append(f"{swimmers[key].name} ({SESSION_LABELS[session]})")
    for session, members in chosen.items():
        for s in members:
            in_rota[s.family].append(f"{s.name} ({SESSION_LABELS[session]})")
    return in_rota


@dataclass
class Reserve:
    swimmer: Swimmer
    note: str = ""

    @property
    def available(self) -> str:
        return "/".join(SESSION_LABELS[s] for s in self.swimmer.sessions())


def compute_reserves(pool: list, chosen: dict, in_rota: dict) -> tuple[list, list]:
    """Unassigned but eligible swimmers, split into (no sibling in the rota,
    sibling already in the rota)."""
    used = {s.key for members in chosen.values() for s in members}
    unassigned = sorted((s for s in pool if s.key not in used), key=lambda s: s.name)

    by_family = defaultdict(list)
    for s in unassigned:
        by_family[s.family].append(s)

    free, siblings = [], []
    for s in unassigned:
        if s.family in in_rota:
            siblings.append(Reserve(s, "Sibling of " + ", ".join(in_rota[s.family])))
        else:
            others = [o.name for o in by_family[s.family] if o is not s]
            note = f"Sibling of {', '.join(others)} (also reserve)" if others else ""
            free.append(Reserve(s, note))
    return free, siblings


def write_reserves(rota: Rota, free: list, siblings: list):
    """Write the two reserve lists next to the rota (RESERVES_COLUMN onwards)."""
    ws = rota.workbook[rota.sheet]
    c0 = column_index_from_string(RESERVES_COLUMN)
    cols = [get_column_letter(c0 + i) for i in range(3)]

    # (kind, (col1, col2, col3)); kind is title / section / header / data / blank
    rows: list[tuple[str, tuple[str, str, str]]] = [("title", ("Reserves", "", ""))]
    for title, reserves, note_header in [
        ("Available (no sibling in rota)", free, "Note"),
        ("Siblings of swimmers in rota", siblings, "Sibling in rota"),
    ]:
        rows += [("blank", ("", "", "")), ("section", (title, "", "")),
                 ("header", ("Swimmer", "Available", note_header))]
        rows += [("data", (r.swimmer.name, r.available, r.note)) for r in reserves]
        if not reserves:
            rows.append(("data", ("(none)", "", "")))

    # Never overwrite anything already in the sheet.
    last_row = RESERVES_ROW + len(rows) - 1
    used = [f"{c}{r}" for c in cols for r in range(RESERVES_ROW, last_row + 1)
            if ws[f"{c}{r}"].value not in (None, "")]
    if used:
        raise SystemExit(f"[NAC] Cannot write reserves, cells not empty: {used}. "
                         f"Change RESERVES_COLUMN / RESERVES_ROW.")

    bold, plain = Font(name="Arial", bold=True), Font(name="Arial")
    thin = Side(style="thin")
    for i, (kind, value) in enumerate(rows):
        row = RESERVES_ROW + i
        if kind in ("title", "section"):
            cell = ws[f"{cols[0]}{row}"]
            cell.value = value[0]
            cell.font = Font(name="Arial", bold=True, size=12 if kind == "title" else None)
        elif kind in ("header", "data"):
            for col, v in zip(cols, value):
                cell = ws[f"{col}{row}"]
                cell.value = v
                cell.font = bold if kind == "header" else plain
                cell.border = Border(top=thin, bottom=thin, left=thin, right=thin)
                if kind == "header":
                    cell.fill = PatternFill("solid", fgColor="FFFFF2CC")

    for col, width in zip(cols, (28, 11, 40)):
        ws.column_dimensions[col].width = width


def report(rota: Rota, filled: dict, in_rota: dict, free: list, siblings: list):
    print("=" * 60)
    for session, cells in rota.slots.items():
        print(f"[{session} / {SESSION_LABELS[session]}]")
        for cell, role in cells:
            print(f"  {role:>25} ({cell}): {filled.get(cell, '<UNFILLED>')}")

    print("=" * 60)
    families = {f: m for f, m in in_rota.items() if len(m) > 1}
    print(f"Siblings in the rota: {len(families)} families")
    for members in families.values():
        print(f"  {', '.join(members)}")

    for title, reserves in [("Reserves (no sibling in rota)", free),
                            ("Reserves (sibling in rota)", siblings)]:
        print(f"{title}: {len(reserves)}")
        for r in reserves:
            print(f"  {r.swimmer.name:<28} {r.available:<6} {r.note}")


def main():
    parser = argparse.ArgumentParser(description="Fill the NAC gala duty rota.")
    parser.add_argument("--entry_file", default="data/Entries_NAC.pdf",
                        help="Path to the meet entry report (PDF).")
    parser.add_argument("--rota_file", default="output/Rota_NAC_Gala_29Nov2026.xlsx",
                        help="Path to the partially filled rota (Excel).")
    parser.add_argument("--sheet", default="Sheet1", help="Rota worksheet name.")
    parser.add_argument("--output_file", default=None,
                        help="Where to save the filled rota (default: <rota>_filled.xlsx).")
    parser.add_argument("--seed", type=int, default=442, help="Random seed.")
    parser.add_argument("--allow-siblings", action="store_true",
                        help="Allow siblings in different sessions (at most one "
                             "per family per session) if needed to fill the rota.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    swimmers = parse_entries(args.entry_file)
    rota = load_rota(args.rota_file, args.sheet, swimmers)
    pool = build_pool(swimmers, rota)

    chosen, extra_siblings = solve(pool, rota, swimmers, args.allow_siblings, rng)
    filled = fill_rota(rota, chosen, rng)
    in_rota = rota_families(rota, chosen, swimmers)
    free, siblings = compute_reserves(pool, chosen, in_rota)
    write_reserves(rota, free, siblings)
    report(rota, filled, in_rota, free, siblings)

    print("=" * 60)
    complete = True
    for session, cells in rota.slots.items():
        n = len(chosen[session])
        print(f"[NAC] {session}: filled {n}/{len(cells)}")
        complete &= n == len(cells)
    if args.allow_siblings:
        print(f"[NAC] Extra siblings used: {extra_siblings}")

    output_file = args.output_file or re.sub(r"\.xlsx$", "_filled.xlsx", args.rota_file)
    rota.workbook.save(output_file)
    print(f"[NAC] Saved rota to: {output_file}")

    if not complete:
        print("[NAC] No complete schedule found." +
              ("" if args.allow_siblings else " Try again with --allow-siblings."))
        raise SystemExit(1)
    print("Done.")


if __name__ == "__main__":
    main()
