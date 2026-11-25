ADMET Intelligence Platform

A reproducible molecular screening and decision-support application.

Inno-ADMET | DrugFlow Docs

documents.drugflow.com

What the finished application would do

Upload a compound librarySubmit a CSV containing thousands of molecular SMILES.

Standardize chemical structuresValidate SMILES, remove salts where appropriate, calculate fingerprints and descriptors.

Evaluate molecular propertiesPredict solubility, permeability, CYP inhibition, hERG liability and other available ADMET endpoints.

Evaluate model reliabilityCalculate AUROC, AUPRC, ECE, Brier score, risk-coverage curves and bootstrap confidence intervals.

Audit the datasetDetect duplicated structures, scaffold overlap, temporal leakage and other data-quality problems.

Rank candidate compoundsGenerate property profiles, uncertainty estimates and an explainable prioritization report.

Deploy the applicationProvide a web interface, REST API, experiment tracking and reproducible Docker deployment.

Final deliverable

A chemist uploads 10,000 molecules and receives a reproducible report containing predicted properties, potential liabilities, model confidence, quality warnings and a prioritized shortlist for experimental investigation.

This is a research-screening tool, not a replacement for experimental validation or clinical assessment.

7. The architecture I would use

          ADMET INTELLIGENCE

                 |

       ┌─────────┴──────────┐

       |                    |

  CHEMOPS               TRUSTBIOEVAL

       |                    |

SMILES processing      Evaluation metrics

Salt standardization   Calibration

Morgan fingerprints   Bootstrap CI

Descriptors           Risk-coverage

Scaffold splitting    Leakage auditing

       |                    |

       └─────────┬──────────┘

                 |

            ML PIPELINE

                 |

      ADMET prediction models

      Ensemble predictions

      Uncertainty estimation

                 |

      ┌──────────┴──────────┐

      |                     |

 EXPERIMENTS            REPORTS

   MLflow                Model cards

   DVC                   Evaluation

   Docker                Reproducibility

   GitHub Actions        Data audits

      |                     |

      └──────────┬──────────┘

                 |

           WEB APPLICATION

                 |

         FastAPI + React

                 |

         ADMET Dashboard

