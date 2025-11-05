import argparse
from utils import get_logger
from main import ingest_file

logger = get_logger("run_ingestion")

def main():
    parser = argparse.ArgumentParser(description="Run ingestion pipeline for a single book (PDF/EPUB).")
    parser.add_argument("file", type=str, help="Path to file")
    args = parser.parse_args()
    ingest_file(args.file)

if __name__ == "__main__":
    main()