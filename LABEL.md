# Labelling the data

How we label the records. The code is in `src/labeling.py`, and `notebooks/01_labeling.ipynb` prints the numbers below.
There is no ground truth. The labels are our own rules.

The task sheet gives 8 example patterns, like `A-B-A` (a jump to B and straight back), `A-B1-B2-A` (several
wrong places) and `A-B-C` (one jump, then the path goes on). B is always the wrong place.
`tests/test_labeling.py` checks every pattern on a small fake path.

## How the rules work

Every phone is labelled on its own.

1. One point per cell. For a CIRCLE we use the centre, for an ARC the middle of the sector.
2. Segments. Records in a row in the same cell are one segment, so `A-A-A-B-A-A-A` becomes `A-B-A`.
   Every record gets the label of its segment.
3. Far or close. Two segments are far if they are more than `2 × (r1 + r2)` apart.
   r1 and r2 are the radii of the two cells. The task sheet says that 1 × the radii is surely measurement error
   and maybe 2 × too, so we use 2. Every cell counts as at least 1 km big, so far is always more than 4 km.
4. Pass 1: pattern rules. We go through the segments and remember the last one we did not label (A).
   If the next segments (B) are far from A, and soon a segment (C) comes that is far from the B's, then the B's
   are bad when going A → C directly is possible but going through B would need more than 200 km/h.
   - If C is close to A it is a `ping_pong` (one B) or an `excursion` (several B's). Otherwise it is `sideways`.
   - `flicker`: the phone really moves from A to B, but for a moment a record of A comes back. Then that A
     record is the wrong one, not B. This needs the phone to stay at B: if it is back at A right after the
     flicker window, the B's were the wrong records (see "Why a flicker needs the phone to stay at B" below).
5. Pass 2: best path. Some wrong records never come back to A, for example a cell that stays stuck while the
   phone drives on. For these we look for the longest chain of segments where every step is possible.
   A step that is not possible is also allowed, but it counts like losing 20 segments. So a short detour
   is dropped, but a jump with a lot of data on both sides stays unlabelled (a one-way jump), because nothing
   comes back and we can't tell which side is wrong.
   - If every segment counts 1, a stay of hours in one cell is as cheap to drop as one stray record. So we find
     the chain a second time, where a segment counts with its records (up to 30). Then a long stay that ends in
     one impossible jump stays, but a segment with an impossible jump on both sides is still dropped (2 × 20 > 30).
   - A stuck cell also has many records. So a segment counts 1 in the second chain too if its cell comes back
     within 10 segments, more than 120 s later, with a far segment in between (like phone 6622, see README).
   - Only the segments that are on neither chain are `off_path`. So the second chain can only remove labels.
     Where it would add labels it can be wrong: on phone 6601 (22 Oct) it would label the home cell instead of
     far SMS / SIP records.

## Results

6,875 of 535,572 records (1.28%) are bad, in 2,651 of 153,926 segments. 54 one-way jumps stay in the paths.

| Pattern | Pass | Segments | Records |
|---|---|---|---|
| `ping_pong` | 1 | 1,850 | 4,494 |
| `off_path` | 2 | 273 | 1,326 |
| `flicker` | 1 | 375 | 725 |
| `excursion` | 1 | 105 | 195 |
| `sideways` | 1 | 48 | 135 |

`ping_pong`, `excursion` and `sideways` are the patterns of the task sheet. The single-record filter
(`notebooks/03_final_filter.ipynb`) looks for these.

Every bad segment is in `data/bad_segments.csv` with `device` and `step`.

## Why a flicker needs the phone to stay at B

On the map we saw cases like phone 6606, steps 23820-23838 (2026-10-26 20:46-20:48). The phone stays in cells a few
km apart, but `Npcf` and `Nchf` records in the same seconds report a cell 150 km away. Within 120 s the records
take turns between the real place (A) and the far cell (B), and right after that the phone is at A again. If the
flicker rule only checked the records inside the window, it would label the real A records as wrong.

So a flicker also needs the first segment after the window to not be close to A. Otherwise the normal `ping_pong`
rule labels the far B's. `tests/test_labeling.py` has this case (`test_no_flicker_when_the_phone_goes_back_to_a`).

## Cell type and indoor / outdoor

The task sheet says the path may not be realistic when the phone changes between a Macro cell and another cell
type, or between indoor and outdoor, and that it may be better not to look at such segments.
Only 4,567 of the 153,926 segments (3.0%) have such a change right before or after them (a missing cell type
counts as not Macro). They are bad more often (5.0% against 1.6%), but they are only 227 of the 2,651 bad
segments. So we kept the labels as they are. Leaving these segments out of the filter models did not help on
the test phones (see `notebooks/02_filter.ipynb`).

## What we are not sure about

- The 50 m cells. Some cells have `outer_radius = 50`. We think this is a placeholder and not a real size, so
  we count every cell as at least 1 km.
- `off_path` next to a one-way jump. Pass 2 drops the shorter side of a jump that is not possible, unless that
  side is a long stay. The dropped side could still be the right one.
- Stuck cells. In the example of phone 6622 (see README) our labels find all 852 stuck records and label 2 of the
  53 good ones. The biggest bad segment is one piece of that stuck cell (steps 18882-19070, 189 records).
- Two cells far apart that take turns for a long time (a still phone). Which one is wrong depends on which side
  has more segments around it.

## Looking at it in kepler.gl

Open https://kepler.gl/demo and drag in the two files from `kepler/` (phones 6624 and 6601).
`kepler_arcs_clean.csv` is the cleaned path: add an Arc layer from `start_lat`/`start_lon` to `end_lat`/`end_lon`.
`kepler_points.csv` has all records: filter them to `status = bad` and put them on top.

The bad records often look normal on the map. The wrong record is usually a cell that the phone really used a
bit earlier, so it lies on the real road.
Examples in phone 6601: steps 464-533 (`off_path`), 14455-14506 (`ping_pong`), 1488-1500 (`flicker`),
15529-15575 (`ping_pong`).

When we looked closer at single cases on the map, the wrong record was often a core network record (`Npcf`, `Nchf`,
`Nudm`) that reports a far cell in the same second as radio records (`EMM`, `S1-AP`, `NG-AP`) at the real place.
