"""Apply a stored model to one PPG recording (CSV with a PPG column, 125 Hz).

    python predict.py recording.csv --model ppg9_svm

Research code. Not a medical device and not validated outside MIMIC PERform AF.
"""
import argparse
from pathlib import Path

from pipeline.saved_models import NAMES, predict_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--model", choices=NAMES, default="ppg9_svm")
    parser.add_argument("--out", type=Path, help="write the table to this CSV file")
    args = parser.parse_args()
    table = predict_file(args.recording, args.model)
    if args.out:
        table.to_csv(args.out, index=False)
    print(table.round(3).to_string(index=False))
    print("\nEpochs:", table.call.value_counts().to_dict())
