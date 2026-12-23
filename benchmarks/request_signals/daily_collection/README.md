# The daily copy of the City's 311 file

The City of Boston replaces its published new-system file every day, and the file shows only today's value
of every field. The prospective comparison (28 December 2026 to 21 February 2027, 56 days) needs a copy of
each day's file, and a day that was not copied cannot be copied later. This folder is the process that keeps
those copies. It reads the published dataset on data.boston.gov and nothing else.

## What is kept, and where

A private folder outside version control (the store). On this project's computer it is `data/prospective/`
in the main working copy, which Git is told to ignore. Nothing in it is ever committed.

| in the store | what it is |
|---|---|
| `snapshots/` | one reduced copy per distinct publication, as gzip CSV |
| `manifest.jsonl` | one line per copy: when the City published it, when it was fetched, the hash of the full file and of the copy, row count, what the file covers, validation, and what changed since the copy before and since the first one |
| `runs.jsonl` | one line per run, whatever happened |
| `status.json` | rewritten by every run: coverage of the 56 days, failures in a row, disk use |
| `ATTENTION.txt` | exists only while something needs a person |
| `collector/` | the copy of `collect.py` that the scheduled task runs, with the commit it came from |

The reduced copy keeps 22 of the file's 28 columns. It drops the street address (three columns), the
free-text closure comments and the two photograph links. It keeps the case number, because that is what
links one day's copy to the next, and the coordinates, because the park-or-street label in the protocol is
computed from them. A copy can be written back out in the City's full layout, with the dropped columns
empty, and the product's own reader then gives the same table as it gives for the full file. A test checks
that.

## What one run does

1. One small request to the City's catalog: where is the file, and when was it last replaced?
2. If that is the publication already kept, the run records "unchanged" and stops. Once an evening it
   downloads anyway and compares hashes, in case the catalog was not updated.
3. Otherwise it downloads the file, checks it, writes the reduced copy, deletes the download, compares the
   copy with the one before and with the first one, and appends to the manifest.

A failed request is tried up to four times, 20, 60 and 180 seconds apart, longer if the server asks. If the
server refuses access the run stops at once. A run never leaves a half-written copy.

## What it notices

| situation | what is recorded |
|---|---|
| the file has not changed | `unchanged, by the catalog` or `unchanged, checked by hash` |
| the City publishes late | `todays_publication_is_late` in the status from 2 PM |
| the City publishes nothing that day | the day is `no new publication seen` |
| the computer was off all day | the day is `no run`, and `ATTENTION.txt` says that day cannot be recovered |
| every run of a day failed | the day is `every run failed`, with the reasons in `runs.jsonl` |
| an expected column is gone or renamed, or a column name appears twice | nothing is kept and no download is set aside. `ATTENTION.txt` is written and names only columns from the expected list |
| the City added a column | the added column is ignored completely and only the number of added columns is recorded. The copy of the 22 kept columns is made, and `ATTENTION.txt` asks for a look until `ACKNOWLEDGED_ADDITIONAL_COLUMNS` is brought up to date |
| the columns are in another order | nothing changes: they are found by name |
| a column is new | the copy is kept without it, the download is held for review, and `ATTENTION.txt` is written |
| fewer rows than yesterday, repeated case numbers, an unknown status, an old last event | noted in the manifest |

A file fetched in the morning before the City replaces it still counts for the day it was published.

## Running it

```sh
python collect.py run --store <store>       # one collection
python collect.py status --store <store>    # coverage and health
python collect.py verify --store <store>    # recompute every copy's hash
```

`collect.py` uses the standard library only, so it runs on any Python 3.9 or later with nothing installed.

## The schedule on Windows

`setup_task.ps1` copies `collect.py` into the store and registers one task for the current user. It needs no
administrator rights and stores no password. The task runs every day at 10:30 AM, 12:30 PM, 3:30 PM, 7:30 PM
and 10:30 PM, at sign-in, and as soon as possible after a time that was missed because the computer was
asleep or off. `remove_task.ps1` removes it.

Its limits, plainly: it runs only while the user is signed in. If the computer is off or signed out for a
whole day and the City replaces the file before it is back, that day's copy is lost. Waking the computer
for the task works only if the power plan allows wake timers, which this setup does not change.

## What this is not

It scores no forecast and counts nothing by service. It does not read Open311, ticket pages or photographs.
