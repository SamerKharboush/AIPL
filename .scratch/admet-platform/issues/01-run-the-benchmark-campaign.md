# Run the benchmark campaign on real data

Status: ready-for-human
Type: task

The harness is built and tested (`admet_campaign`, Phase 4, commit `bb21a48`). It has never
been pointed at a real endpoint. Until it is, **every audited number in `docs/SPEC.md` §5 is
a capability comparison, not an accuracy result**, and `admet_campaign/report.py` emits a
non-suppressible banner saying exactly that.

What the run needs, none of which an implementer can supply:

- **The corpora.** TDC's 22 ADMET endpoints, Polaris, and the ASAP/OpenADMET temporal blind
  set (see ticket 07). `pytdc` is not an approved dependency and there is no network in the
  implementer sandbox, so the data has to be fetched by a human and fed through
  `LocalCsvSource` with a pinned `expected_digest`.
- **Compute.** 22 endpoints x >=3 seeds x nested CV. This machine currently kills
  long-running processes under memory pressure.
- **The published baseline numbers**, each from a cited source. The harness has the field and
  leaves it `None`; a human fills it. Numbers quoted from a model's memory are not acceptable
  here — that is the failure this project exists to document.

Exit condition: `render_campaign` emits a table where our audited number, its CI, the cited
published number and the delta all have real values, and the banner can be replaced with a
statement of what was actually measured.
