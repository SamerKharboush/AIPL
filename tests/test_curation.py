"""The curation rules, as executable claims.

These tests exist because every benchmark number rests on them. A silent change to how
a censored measurement, a predicted column or a replicate disagreement is handled would
move every reported metric without touching a line of modelling code, and nothing else
in the suite would notice.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from admet_models.types import TaskType
from scripts.curation.build import curate_one
from scripts.curation.specs import SPECS_BY_NAME, CurationSpec

_CHEMBL_COLUMNS = (
    "Molecule ChEMBL ID",
    "Smiles",
    "Standard Type",
    "Standard Relation",
    "Standard Value",
    "Standard Units",
    "Assay Description",
    "Document Year",
)


def _write_chembl(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_CHEMBL_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in _CHEMBL_COLUMNS})


def _chembl_row(
    smiles: str,
    value: str,
    units: str,
    *,
    relation: str = "'='",
    assay: str = "",
    year: str = "2010.0",
) -> dict[str, str]:
    return {
        "Molecule ChEMBL ID": "CHEMBL1",
        "Smiles": smiles,
        "Standard Type": "X",
        "Standard Relation": relation,
        "Standard Value": value,
        "Standard Units": units,
        "Assay Description": assay,
        "Document Year": year,
    }


def _values(spec: CurationSpec, root: Path) -> list[float]:
    return [row.value for row in spec.loader(root)]


class TestCensoredMeasurementsAreDropped:
    """``> 100`` is not a measurement of 100.

    Keeping a censored row at its bound invents a precise label the assay never
    produced, and a model scored against those labels reports an accuracy the
    underlying experiment does not support.
    """

    def test_only_exact_relations_survive(self, tmp_path: Path) -> None:
        _write_chembl(
            tmp_path / "cl" / "chembl_cl_raw_data.csv",
            [
                _chembl_row("CCO", "10", "mL.min-1.kg-1"),
                _chembl_row("CCC", "100", "mL.min-1.kg-1", relation="'>'"),
                _chembl_row("CCCC", "1", "mL.min-1.kg-1", relation="'<'"),
                _chembl_row("CCCCC", "50", "mL.min-1.kg-1", relation="'>='"),
            ],
        )
        values = _values(SPECS_BY_NAME["clearance_invivo"], tmp_path)
        assert values == [pytest.approx(1.0)]  # log10(10); the three censored rows are gone


class TestOneAssayConventionPerEndpoint:
    """Clearance in mL/min/g is a different quantity from mL/min/kg.

    ChEMBL ships both in one export. Converting between them is impossible without the
    liver weight the measurement was normalised by, so one group has to be dropped
    rather than blended into a column that then means two things at once.
    """

    def test_the_other_unit_group_is_dropped(self, tmp_path: Path) -> None:
        _write_chembl(
            tmp_path / "cl" / "chembl_cl_raw_data.csv",
            [
                _chembl_row("CCO", "10", "mL.min-1.kg-1"),
                _chembl_row("CCC", "77", "mL.min-1.g-1"),
                _chembl_row("CCCC", "5", "%"),
            ],
        )
        assert _values(SPECS_BY_NAME["clearance_invivo"], tmp_path) == [pytest.approx(1.0)]

    def test_cyp_isoforms_do_not_bleed_into_each_other(self, tmp_path: Path) -> None:
        _write_chembl(
            tmp_path / "cyp" / "chembl_cyp_raw_data.csv",
            [
                _chembl_row("CCO", "1000", "nM", assay="Inhibition of human CYP3A4"),
                _chembl_row("CCC", "10", "nM", assay="Inhibition of CYP2D6"),
            ],
        )
        # pIC50 = 9 - log10(1000) = 6 for the only CYP3A4 row.
        assert _values(SPECS_BY_NAME["cyp3a4_inhibition"], tmp_path) == [pytest.approx(6.0)]
        assert _values(SPECS_BY_NAME["cyp2d6_inhibition"], tmp_path) == [pytest.approx(8.0)]


class TestPredictedColumnsAreNeverLabels:
    """Training on another model's output measures agreement, not accuracy."""

    def test_lipophilicity_reads_the_measurement_not_slogd(self, tmp_path: Path) -> None:
        path = tmp_path / "logd" / "LogD_AZ_raw_data.csv"
        path.parent.mkdir(parents=True)
        path.write_text("smiles,AZ_LogD7.4,SLogD\nCCO,2.80,9.99\n", encoding="utf-8")
        assert _values(SPECS_BY_NAME["lipophilicity_logd74"], tmp_path) == [pytest.approx(2.80)]

    def test_esol_reads_the_measurement_not_the_prediction(self, tmp_path: Path) -> None:
        path = tmp_path / "solubility" / "delaney 2004.txt"
        path.parent.mkdir(parents=True)
        path.write_text(
            "Compound ID,measured log(solubility:mol/L),"
            "ESOL predicted log(solubility:mol/L),SMILES\n"
            "Ethanol,-0.77,-9.99,CCO\n",
            encoding="utf-8",
        )
        assert _values(SPECS_BY_NAME["aqueous_solubility_esol"], tmp_path) == [pytest.approx(-0.77)]


class TestDeduplicationCollapsesAtTheSkeleton:
    """Why the collapse has to happen during curation, not be left to the audit.

    ``trustbioeval.audit.check_structure_key_crossing`` treats a match on the InChIKey
    skeleton as a CRITICAL leakage crossing. A corpus that still holds two stereoisomers
    of one compound therefore refuses to evaluate as soon as a split separates them, so
    the corpus would be unusable rather than merely imperfect.
    """

    def test_stereoisomers_collapse_to_one_structure(self, tmp_path: Path) -> None:
        path = tmp_path / "logd" / "LogD_AZ_raw_data.csv"
        path.parent.mkdir(parents=True)
        # The same molecule written three ways: no stereo, R and S.
        path.write_text(
            "smiles,AZ_LogD7.4,SLogD\n"
            "CC(N)C(=O)O,1.0,0\n"
            "C[C@H](N)C(=O)O,2.0,0\n"
            "C[C@@H](N)C(=O)O,3.0,0\n",
            encoding="utf-8",
        )
        outcome = curate_one(SPECS_BY_NAME["lipophilicity_logd74"], tmp_path, tmp_path / "out")
        assert outcome.n_raw_rows == 3
        assert outcome.n_structures == 1
        assert outcome.n_collapsed_replicates == 2
        rows = list(csv.DictReader((tmp_path / "out" / "lipophilicity_logd74.csv").open()))
        assert float(rows[0]["label"]) == pytest.approx(2.0)  # median of 1, 2, 3


class TestReplicateDisagreement:
    def test_a_tied_binary_label_is_dropped_not_guessed(self, tmp_path: Path) -> None:
        path = tmp_path / "bbb" / "classification_extended_test.csv"
        path.parent.mkdir(parents=True)
        # One structure labelled both ways an equal number of times, plus a clean one.
        path.write_text(
            "Smiles,value,source,property\nCCO,1,B3DB,bbb\nCCO,0,B3DB,bbb\nc1ccccc1,1,B3DB,bbb\n",
            encoding="utf-8",
        )
        outcome = curate_one(SPECS_BY_NAME["bbb_penetration_b3db"], tmp_path, tmp_path / "out")
        assert outcome.n_label_conflicts_dropped == 1
        assert outcome.n_structures == 1

    def test_a_majority_binary_label_wins(self, tmp_path: Path) -> None:
        path = tmp_path / "bbb" / "classification_extended_test.csv"
        path.parent.mkdir(parents=True)
        path.write_text(
            "Smiles,value,source,property\nCCO,1,B3DB,bbb\nCCO,1,B3DB,bbb\nCCO,0,B3DB,bbb\n",
            encoding="utf-8",
        )
        outcome = curate_one(SPECS_BY_NAME["bbb_penetration_b3db"], tmp_path, tmp_path / "out")
        assert outcome.n_label_conflicts_dropped == 0
        assert outcome.n_structures == 1
        rows = list(csv.DictReader((tmp_path / "out" / "bbb_penetration_b3db.csv").open()))
        assert float(rows[0]["label"]) == 1.0


class TestDatedEndpoints:
    def test_the_earliest_year_becomes_the_date(self, tmp_path: Path) -> None:
        """A temporal split must order on when a structure first appeared.

        Taking a later replicate's year would move a structure forward in time and let a
        measurement that was already published count as part of the future.
        """
        _write_chembl(
            tmp_path / "ppb" / "chembl_ppb_raw_data.csv",
            [
                _chembl_row("CCO", "50", "%", year="2015.0"),
                _chembl_row("CCO", "60", "%", year="2003.0"),
            ],
        )
        outcome = curate_one(SPECS_BY_NAME["plasma_protein_binding"], tmp_path, tmp_path / "out")
        assert outcome.has_dates
        rows = list(csv.DictReader((tmp_path / "out" / "plasma_protein_binding.csv").open()))
        assert rows[0]["date"] == "2003-01-01"
        assert float(rows[0]["label"]) == pytest.approx(55.0)

    def test_a_structure_with_no_year_is_dropped_from_a_dated_endpoint(
        self, tmp_path: Path
    ) -> None:
        _write_chembl(
            tmp_path / "ppb" / "chembl_ppb_raw_data.csv",
            [
                _chembl_row("CCO", "50", "%", year=""),
                _chembl_row("c1ccccc1", "70", "%", year="2011.0"),
            ],
        )
        outcome = curate_one(SPECS_BY_NAME["plasma_protein_binding"], tmp_path, tmp_path / "out")
        assert outcome.n_structures == 1
        assert outcome.n_label_conflicts_dropped == 1


class TestTheWrittenCorpusIsPinned:
    def test_the_digest_matches_a_fresh_read_of_the_csv(self, tmp_path: Path) -> None:
        """The manifest digest has to be the one the campaign recomputes on read.

        If curation recorded a digest over its in-memory rows and the campaign computed
        one over the parsed file, a formatting difference would break every pin.
        """
        from admet_campaign.sources import LocalCsvSource

        path = tmp_path / "logd" / "LogD_AZ_raw_data.csv"
        path.parent.mkdir(parents=True)
        path.write_text("smiles,AZ_LogD7.4,SLogD\nCCO,2.8,0\nc1ccccc1,2.1,0\n", encoding="utf-8")
        outcome = curate_one(SPECS_BY_NAME["lipophilicity_logd74"], tmp_path, tmp_path / "out")

        reread = LocalCsvSource(
            outcome.path,
            endpoint_name=outcome.name,
            task_type=TaskType.REGRESSION,
            smiles_column="smiles",
            label_column="label",
            expected_digest=outcome.digest,
        ).fetch()
        assert reread.digest.hexdigest == outcome.digest
