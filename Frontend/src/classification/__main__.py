# The menu: each command runs one file

import argparse

from src.classification.models import ALL_MODELS


def main():
    p = argparse.ArgumentParser(prog="python -m src.classification",
                                description="IsCanceled classification")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="data check + leakage evidence")
    sub.add_parser("prepare", help="run cleaning and print the log")
    sub.add_parser("eda", help="plots, skewness and outliers on the training set")
    t = sub.add_parser("train", help="baseline + 3 tuned configs for a model")
    t.add_argument("--model", required=True, choices=list(ALL_MODELS) + ["all"])
    sub.add_parser("pca_lda", help="original vs PCA vs LDA")
    sub.add_parser("final", help="compare models, evaluate on test once, save the winner")
    sub.add_parser("predict", help="predict one booking with the saved model")
    args = p.parse_args()

    if args.command == "audit":
        from src.classification.audit import run_audit
        run_audit()
    elif args.command == "prepare":
        from src.classification.data import prepare_data
        train, test, params = prepare_data()
        print("train", train.shape, "| test", test.shape, "| learned params", params)
    elif args.command == "eda":
        from src.classification.eda import run_eda
        run_eda()
    elif args.command == "train":
        from src.classification.data import prepare_data, to_xy
        from src.classification.experiment import run_model
        train, _test, _ = prepare_data()
        X, y = to_xy(train)
        keys = list(ALL_MODELS) if args.model == "all" else [args.model]
        for k in keys:
            run_model(ALL_MODELS[k], X, y)
    elif args.command == "pca_lda":
        from src.classification.dimred import run_dimred
        run_dimred()
    elif args.command == "final":
        from src.classification.final import run_final
        run_final()
    elif args.command == "predict":
        from src.classification.predict import interactive
        interactive()


if __name__ == "__main__":
    main()
