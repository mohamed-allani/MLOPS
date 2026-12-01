"""Entry point: run the pipeline steps via CLI arguments."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Churn ML pipeline")
    parser.add_argument(
        "--step",
        choices=["prepare", "train", "evaluate", "all"],
        default="all",
        help="Step to run",
    )
    parser.add_argument("--data", default="Churn_Modelling.csv", help="CSV path")
    parser.add_argument("--model", default="classifier.joblib", help="Model path")
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data(args.data)
    print(f"Data ready: train={x_train.shape}, test={x_test.shape}")
    if args.step == "prepare":
        return

    if args.step in ("train", "all"):
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.step in ("evaluate", "all"):
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
