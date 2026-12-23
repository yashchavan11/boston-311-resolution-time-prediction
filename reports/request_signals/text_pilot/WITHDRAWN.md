# The description pilot's tables were withdrawn

Four tables stood in this folder: `gains.csv`, `keywords.csv`, `templates.csv` and `description_against_team.csv`.

**What they were.** The results of a pilot run on 23 December 2026 on the redacted descriptions of 14 sampled opening days, read through the City's Open311 interface: presence flags, keyword rules and word counts, each added to the locked forecast, with a shuffled-text control (`benchmarks/request_signals/text_pilot.py`).

**Why they are gone.** The pilot was run before Yash's instruction to defer all fitting on what residents wrote had reached the work. Its results are withdrawn until the City has answered about permission. They are not used for model selection or for any product decision, and no recommendation, protocol test or prototype behaviour rests on them.

**A defect they had.** `gains.csv` held five rows computed from groups of 3 to 7 requests. This project writes nothing for a group under 11. The cause, the fix and the audit of every other table are recorded in `docs/product/request_signals.md`, in the section on the suppression defect.

**What remains.** The tables were removed in a normal commit. The branch's history was not rewritten, so earlier commits still hold them (`fe1d86d`, `a5af04c`). The code is kept and cannot run while `benchmarks/request_signals/pause.py` is on. The sample is on one machine, in a folder that Git ignores, and is not analysed further.
