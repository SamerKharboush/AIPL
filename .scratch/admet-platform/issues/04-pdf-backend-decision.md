# PDF backend for the Screening Report

Status: ready-for-human
Type: task

SPEC.md §2 scope item 7 requires the Screening Report in **HTML + PDF + JSON**. Phase 5a
implements HTML and JSON for real, and registers the PDF renderer as
available-when-a-backend-is (the `branch_a.py` pattern): `is_available()` is False and
`unavailable_reason()` names this ticket. The HTML ships a `@media print` stylesheet, so a
browser can already produce a faithful PDF.

The options, and why none is obviously right:

- **WeasyPrint** — best CSS fidelity, so the PDF matches the HTML we already style. But it
  needs GTK/Pango/Cairo system libraries, which is an awkward install on Windows and adds
  weight to the Docker image.
- **ReportLab** — pure Python, installs anywhere, no system libraries. But it does not render
  our HTML; the report layout would have to be written a second time, which is exactly the
  "two renderers that drift apart" problem.
- **Headless Chromium** (via Playwright) — perfect fidelity, prints the real HTML, but pulls a
  browser into the image.
- **Leave it to the browser's print dialog** and drop the PDF from the API surface. Honest and
  free, but it is a stated scope item, so dropping it is a spec change and therefore the
  human's call.

Whichever is chosen, the non-removable research-screening statement and the
not-yet-benchmarked statement must survive into the PDF.
