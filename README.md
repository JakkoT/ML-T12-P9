# T12 - P9 - Improving trajectory data in mobile networks

Team project for the Machine Learning course (University of Tartu, fall 2026). The data and the task come from Reach-U.

## What is this about

Mobile network data only tells us which cell a phone used, not where the phone really was.
A cell can be under 100 m or up to 74 km big, so the path of a phone wobbles a lot.
Most of that is normal. But some records show movements that can't happen, for example a jump to a cell 50 km
away and straight back.

The project has two parts:

1. **Label the bad records** with rules. [`LABEL.md`](LABEL.md) explains how.
2. **Main task: find a simple filter on single records**, like `message_name IN (...) AND cell_updated_flag = x`.
   The data arrives in partitions and some arrive late. Then the records can't be sorted by time, so a filter
   can only look at one record at a time.

The task sheet (`task_sheet.xlsx`) also says to keep only 8 application names (EMM, ESM, S1-AP, S1-AP-VOICE, 5GMM,
5GSM, Nsmf, NG-AP). We call this the application filter. The sheet says it "eliminates 80% of irregular movements"
and asks if there is any additional cleanup filter.

We set ourselves a target: catch at least 50% of the bad records and remove less than 5% of the good ones, on
phones the model has not seen.

Words we use:

- bad record: a record that our rules label for removal
- bad segment: records in a row in the same cell that are all bad. We count one bad segment as one wrong movement.

## Results

We think a bad record usually looks normal on its own. It is wrong because of the records around it.
So we did not find a single-record filter that reaches the target on new phones. If the records of 15 minutes can
be sorted, a random forest on the neighbouring records reaches it.

### Labels

Our rules label 6,875 of 535,572 records (1.28%) as bad, in 2,651 bad segments (see [`LABEL.md`](LABEL.md) and
[`notebooks/01_labeling.ipynb`](notebooks/01_labeling.ipynb)).

### Single-record filter (main task)

- **Filter for the task sheet patterns** (`ping_pong`, `excursion`, `sideways`), [`notebooks/03_final_filter.ipynb`](notebooks/03_final_filter.ipynb).
  A decision tree of depth 4 with the per-device threshold rule. It prints as:

  ```
  cell_updated_flag = '0' AND device_interface_type = '5GS'
  AND message_name NOT IN ('NsmfPDUSession_UpdateSMContext', 'NamfComm_N1N2MessageTransfer')
  ```

  (plus one small clause for `NamfComm_N1N2MessageTransfer` in `mRRU` cells).

  | | Bad records caught | Good records removed | Wrong movements gone |
  |---|---|---|---|
  | cross-validation, 17 phones | 61% | 2.5% | |
  | 6 test phones | 13% | 1.5% | 54% (random filter of the same size: 2.5%) |

  For comparison, on the 6 test phones the application filter removes 16.6% of all records and 69% of the wrong
  movements.

  It reaches the target in cross-validation, but not on the test phones. There, 339 of the 623 bad records are on
  phone 6622, most of them its stuck 5G cell (see below), which looks like a normal record. On the test phones even
  the best possible rule (picked with their labels) catches at most 28.5% if it has to hold on at least 3 phones, so we don't think a
  single-record filter reaches 50% on new phones.
  In wrong movements it does better: 54% of them are gone while only 3.9% of the records are removed. But on phone
  6601 the filter catches almost none of the bad records (1%), so we think the movements there go away because it
  removes the records around them, and we don't know which side is right there. Without 6601 it is 49%.
- **Filter for all our patterns** (also `flicker` and `off_path`), [`notebooks/02_filter.ipynb`](notebooks/02_filter.ipynb).
  In cross-validation the models catch 46-50% of the bad records with less than 5% of the good ones removed.
  On the 6 test phones they catch much less, and most remove too many good records (one threshold for all phones,
  5% budget):

  | Filter | Bad records caught | Good records removed |
  |---|---|---|
  | application filter | 28% | 11.2% |
  | decision tree | 24% | 6.5% |
  | L1 logistic regression | 27% | 12.4% |
  | random forest | 17% | 3.3% |
  | gradient boosting | 21% | 6.0% |

  With the per-device threshold rule they remove 2.7-7.0% of the good records, but catch only 12-25%.
- The per-device threshold rule: the lowest threshold where at least 80% of the training phones remove less than
  a budget of their good records (5% in notebook 02, 4% in notebooks 03 and 04). With a 4% budget the share of good
  records removed held on the test phones in notebook 03 (1.5%, every phone under 4%).
- Leaving out the segments next to a change of cell type or indoor/outdoor, as the task sheet suggests, does
  not help on the test phones.
- On all 23 phones the application filter removes 16.2% of the records, and 68.0% of all our bad segments are gone.
  A random filter of the same size gets 10.5%. We don't know how Reach-U counts the 80%.
- On top of the application filter we found nothing to add.

### Model inside time partitions

[`notebooks/04_partitions.ipynb`](notebooks/04_partitions.ipynb). If the records of one partition can be sorted, a
random forest on features of the neighbouring segments in the same partition finds the bad records: how far
the segments before and after are, whether they are close to each other, the time gaps, the segment size and where
it is in the partition (`src/partitions.py`). The rules only make the labels, the prediction is the model alone.
Results for all our patterns, counting one record per second, with the partition borders moved to 2-4 different
places on the test phones:

| Partition | Cross-validation: found / good removed | 6 test phones: found / good removed |
|---|---|---|
| 5 min | 72% / 2.4% | 49-51% / 2.5-2.6% |
| 15 min | 76% / 2.4% | **60-68% / 1.9-2.1%** |
| 1 h | 79% / 2.8% | 75-92% / 2.4-2.7% |

- With 15 min partitions this reaches our target. With the borders on the full quarter hour, 5 of the 6 test phones
  stay under 5%, but 6624 loses 7.3% of its good records. The mean over the 6 phones is 70%, and without phone 6622
  it is 75%.
- The forest has big leaves (at least 300 records), and in training every segment counts once (weight 1 / records
  of the segment), so a stuck cell with hundreds of records does not count hundreds of times.
- A logistic regression on the same features is as good in cross-validation (77% against 76% found, both with
  2.4% of the good records removed). On the test phones the forest finds more: 60-68% against 56-59%, with about the same share of
  good records removed (1.9-2.1%).
- 15% of the bad training records have no far segment next to them inside their partition. A model that only sees
  the neighbours can't find those.
- On 6622 the model can't tell which side of the stuck cell is wrong inside 15 minutes: in that episode it removes
  6 of the 10 good records and 217 of the 439 stuck ones, so that part of the path does not get better.

### Stuck cell example

We think the application filter can also hide a real movement. On 22 Oct, 16:09-19:03, phone 6622 reports one 5G
cell 852 times, while 53 LTE records in between show the phone up to 23 km further south. The filter keeps 667 of
the stuck records and removes all 53 others. The path then looks calm, but we think it is in the wrong place for
3 hours. Our labels mark all 852 stuck records as bad.

### Limitations

- There is no ground truth. All scores say how well a filter or model agrees with our own labelling rules.
- We also looked at the 6 test phones during the project, so the test numbers may be a bit optimistic.
- The forest settings were chosen with cross-validation on an earlier version of the labels and not tuned again.
  On the current labels the logistic regression is as good in cross-validation.
- The partition model needs the records of one partition sorted by time, which the task sheet says is not always
  possible.

## Data

The data is 23 phones from 19-26 Oct 2026, one CSV per phone. Only the records of two phones are in the repo
(in `kepler/`). For the rest put `Reach-U trajectory cleanup ML project v3.zip` in the project folder (ask a team
member). There are no labels, so we make them ourselves. The coordinates are not the true locations, but the
distances are still right.

The filter may use these fields of a record: `network`, `rat_id`, `cell_updated_flag`, `device_interface_type`,
`server`, `application_name`, `message_name`, `apn_name`, `indoor` and `celltype_name`.

## How to run

We use [uv](https://docs.astral.sh/uv/):

```bash
uv sync
unzip 'Reach-U trajectory cleanup ML project v3.zip' -x '__MACOSX/*' '*.xlsx' -d data/raw
uv run python -m pytest
uv run jupyter lab        # run notebooks 01, 02, 03 and 04 in order
```

Without uv: `pip install pandas numpy matplotlib scikit-learn jupyter pytest`.

To look at a path on a map, open https://kepler.gl/demo and drag in the files from `kepler/`.

## Team

Anup Kumar, Jakko Turro, Märt Kilgi and Markus Tõnson

Project owner: Teet Jagomägi (Reach-U)
