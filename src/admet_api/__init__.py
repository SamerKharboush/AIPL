"""FastAPI serving layer, provenance, async jobs and Screening Reports.

No endpoint accuracy claim is made for a request-specific model fit. The checked-in
campaign records cover a limited set of pinned corpora; the report renderers state that
their results do not transfer to a caller-supplied corpus.
"""

from admet_api.app import MAX_LIBRARY_ROWS, LibraryStore, create_app
from admet_api.features import LibraryFeatureCache, LibraryFeatures, RowRejection
from admet_api.jobs import JobFailure, JobId, JobQueue, JobState
from admet_api.prioritize import (
    ConformalEvidence,
    LiabilityFlag,
    PrioritizedShortlist,
    RankedCompound,
    build_shortlist,
)
from admet_api.provenance import (
    API_VERSION,
    EndpointProvenance,
    Provenance,
    environment_block,
    provenance_from_report,
)
from admet_api.screening import (
    EndpointSpec,
    ScreeningRequest,
    ScreeningResult,
    UnavailableEndpointError,
    derive_job_id,
    request_from_provenance,
    run_screening,
)
from admet_api.screening_report import (
    HTMLRenderer,
    JSONRenderer,
    PDFRenderer,
    available_renderers,
    get_renderer,
    render_html,
    render_json,
    unavailable_renderers,
)

__all__ = [
    "API_VERSION",
    "MAX_LIBRARY_ROWS",
    "ConformalEvidence",
    "EndpointProvenance",
    "EndpointSpec",
    "HTMLRenderer",
    "JSONRenderer",
    "JobFailure",
    "JobId",
    "JobQueue",
    "JobState",
    "LiabilityFlag",
    "LibraryFeatureCache",
    "LibraryFeatures",
    "LibraryStore",
    "PDFRenderer",
    "PrioritizedShortlist",
    "Provenance",
    "RankedCompound",
    "RowRejection",
    "ScreeningRequest",
    "ScreeningResult",
    "UnavailableEndpointError",
    "available_renderers",
    "build_shortlist",
    "create_app",
    "derive_job_id",
    "environment_block",
    "get_renderer",
    "provenance_from_report",
    "render_html",
    "render_json",
    "request_from_provenance",
    "run_screening",
    "unavailable_renderers",
]
