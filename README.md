# NAC Gala Scheduler

`nac.py` fills in the empty swimmer slots of a partially completed duty rota
for a NAC swimming gala. It reads the swimmers and their events from the meet
entry report, then writes a completed rota and a list of reserves to a new Excel
file.

## Setup

Requires Python 3.10+. Use the `nac` conda environment, or install the
dependencies into any environment:

```bash
conda activate nac
pip install pypdf openpyxl
```

## Inputs

| Input | Default | Description |
|---|---|---|
| Entry report (PDF) | `data/Entries_NAC.pdf` | Meet entry report: one line per swimmer (`Last, First (age)`), followed by their events (`# 2E Girl 17 & Over 200 Free ...`). |
| Partial rota (Excel) | `output/Rota_NAC_Gala_29Nov2026.xlsx` | The rota sheet (`Sheet1`) has the role names in column B, Session 1 (AM) in column C and Session 2 (PM) in column D. Empty cells are the slots to fill. Adult volunteers and swimmers can already be filled in; anything already there is kept. |

Write swimmers already placed in the rota as `Last, First` (for example
`Pounch, Aaron`). The scheduler recognises them, treats them as assigned and
takes their siblings into account. Names written as `First Last` are treated
as adult volunteers and ignored.

## Running

From the repository root:

```bash
python nac.py
```

This uses the default input files and writes
`output/Rota_NAC_Gala_29Nov2026_filled.xlsx`. The original rota is never
modified.

Options:

| Option | Description |
|---|---|
| `--entry_file PATH` | Entry report PDF (default `data/Entries_NAC.pdf`). |
| `--rota_file PATH` | Partial rota Excel file (default `output/Rota_NAC_Gala_29Nov2026.xlsx`). |
| `--sheet NAME` | Worksheet containing the rota (default `Sheet1`). |
| `--output_file PATH` | Where to save the filled rota (default `<rota_file>_filled.xlsx`). |
| `--seed N` | Random seed (default `442`). Different seeds give different valid rotas. |
| `--allow-siblings` | Allow siblings to be assigned, but only in different sessions. Use this if the script reports that no complete schedule exists. |

Example for a different gala:

```bash
python nac.py --entry_file data/Entries_NAC.pdf \
              --rota_file output/Rota_NAC_Gala_29Nov2026.xlsx \
              --output_file output/Rota_final.xlsx --seed 7
```

Always run it on the original partial rota, not on a `_filled.xlsx` file. The
script refuses to write the reserves table over cells that already contain
something.

## Scheduling rules

- A swimmer can only take a slot in a session in which they have at least one
  event. The events in each session are set in `SESSIONS`.
- Each swimmer gets at most one job for the whole gala. Once a swimmer is used
  in one session, they are not used in the other.
- Swimmers listed in `SKIP_SWIMMERS` are never assigned.
- Siblings: by default, at most one swimmer per family is assigned for the
  whole gala. With `--allow-siblings`, siblings may be used, but never in the
  same session, and only as many as are needed to fill the rota.
- Roles in `EXCLUDE_ROLES` (currently Results and Backstroke Ledges) are left
  empty.
- Roles in `ROLE_SESSIONS` are only filled in the listed sessions (currently
  Takedown is filled in Session 2 only).

The scheduler solves the assignment exactly, as a min-cost max-flow. If a
complete rota exists, it finds one; otherwise it fills as much as possible,
reports the shortfall for each session and exits with an error code.

## Output

The filled Excel file contains:

- **The completed rota**, with the new names written as `Last, First` in the
  empty slots.
- **A reserves table** (starting at `F2`, set by `RESERVES_COLUMN` and
  `RESERVES_ROW`): eligible swimmers who were not assigned, each with the
  sessions they can cover, in two groups:
  - *Available (no sibling in rota)*. Two unassigned siblings in this group
    are marked "also reserve".
  - *Siblings of swimmers in rota*, with the sibling already assigned and
    their session.

The same rota and reserves lists are printed to the terminal.

## Configuration (top of `nac.py`)

| Setting | Purpose |
|---|---|
| `SKIP_SWIMMERS` | Swimmers (`Last, First`) who must not be given a job. |
| `SESSIONS` | Event numbers in each session (`S1` = AM, `S2` = PM). |
| `EXCLUDE_ROLES` | Roles never filled with swimmers. |
| `ROLE_SESSIONS` | Roles that only exist in some sessions, e.g. `{"Takedown": ["S2"]}`. |
| `SIBLINGS` | Explicit sibling groups (lists of `Last, First`). By default, swimmers with the same surname are treated as siblings; use this for siblings with different surnames, or to separate unrelated swimmers who share a surname (give each their own group). |
| `ROTA_ROLE_COLUMN`, `ROTA_SESSION_COLUMNS` | Rota layout in the Excel sheet. |
| `RESERVES_COLUMN`, `RESERVES_ROW` | Where the reserves table is written. |

Names are matched by surname and first given name, ignoring case, spaces and
punctuation. For example, `Mc Cormack, Sophie` matches `McCormack, Sophie` and
`Glushchenko, Sean` matches `Glushchenko, Sean Nikolay`.
