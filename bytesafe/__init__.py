import pathlib

ROOT = pathlib.Path(__file__).parent.parent
DATASET_PATH = ROOT / "dataset" / "input_files"
TRAIN_DATASET = DATASET_PATH / "train.csv"
TEST_DATASET = DATASET_PATH / "test_new.csv"
