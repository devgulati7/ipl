"""Self-Improving IPL Prediction System.

Module map (see IPL_MASTER_PROMPT.md sections in brackets):
    ingest       raw -> interim, alias/venue/name normalisation      [3, 4]
    ratings      as-of-date player rating engine, Bayesian shrinkage  [5]
    features     ball-state -> feature vector (SINGLE source of truth)[5]
    ball_model   multiclass next-ball outcome model                   [5]
    simulator    Monte Carlo innings/match simulator                  [6]
    match_model  baseline direct win classifier (comparison only)     [1, 7]
    evaluate     THE HARNESS: splits, baselines, metrics, bootstrap   [7, 8]
    predict      live CLI                                             [9]
    update       post-match feedback ingestion                        [10]
    calibrate    probability calibration + drift monitoring           [5, 10]
    config       shared: load base.yaml, seeding, run ids
"""

__version__ = "0.0.0"
