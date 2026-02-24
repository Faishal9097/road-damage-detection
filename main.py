"""
Main entry point - Updated for local dataset usage
"""

import sys
from pathlib import Path
import argparse

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from config import print_config_summary, DATASET_SOURCE_PATH
from utils import setup_logger

logger = setup_logger(__name__)


def main():
    """Main function to run the complete pipeline"""

    parser = argparse.ArgumentParser(
        description="Road Damage Detection - Local Dataset Version",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Complete pipeline
  python main.py --all

  # Setup dataset only
  python main.py --setup

  # Analyze dataset only
  python main.py --analyze

  # Train model only
  python main.py --train

  # Generate submission only
  python main.py --submit

  # Run demo only
  python main.py --demo
        """
    )

    parser.add_argument("--all", action="store_true", help="Run complete pipeline")
    parser.add_argument("--setup", action="store_true", help="Setup dataset only")
    parser.add_argument("--analyze", action="store_true", help="Analyze dataset only")
    parser.add_argument("--train", action="store_true", help="Train model only")
    parser.add_argument("--submit", action="store_true", help="Generate submission only")
    parser.add_argument("--demo", action="store_true", help="Run demo only")
    parser.add_argument("--verify", action="store_true", help="Verify dataset only")
    parser.add_argument("--symlinks", action="store_true", help="Use symbolic links for dataset")

    args = parser.parse_args()

    print("=" * 60)
    print("ROAD DAMAGE DETECTION - LOCAL VERSION")
    print("=" * 60)

    # Print configuration
    print_config_summary()

    # Check if source dataset exists
    if not DATASET_SOURCE_PATH.exists():
        print(f"\n❌ Dataset not found at: {DATASET_SOURCE_PATH}")
        print("\nPlease update DATASET_SOURCE_PATH in config.py")
        print(f"Current path: {DATASET_SOURCE_PATH}")
        return

    # Run complete pipeline
    if args.all:
        print("\n🚀 Running complete pipeline...")

        # Import modules as needed
        from data_manager import DatasetManager
        from dataset_analyzer import DatasetAnalyzer
        from model_trainer import ModelTrainer
        from submission_generator import SubmissionGenerator
        from inference import RoadDamageDetector

        # Step 1: Setup dataset
        print("\n1️⃣  Setting up dataset...")
        manager = DatasetManager()
        if not manager.setup_dataset(use_symlinks=args.symlinks):
            print("❌ Dataset setup failed. Exiting.")
            return

        # Step 2: Analyze dataset
        print("\n2️⃣  Analyzing dataset...")
        analyzer = DatasetAnalyzer()
        analyzer.generate_comprehensive_report()

        # Step 3: Train model
        print("\n3️⃣  Training model...")
        trainer = ModelTrainer()
        if not trainer.run_full_pipeline():
            print("⚠️  Training had issues. Continuing anyway...")

        # Step 4: Generate submission
        print("\n4️⃣  Generating submission...")
        generator = SubmissionGenerator()
        if not generator.run_full_submission_pipeline():
            print("⚠️  Submission generation had issues.")

        # Step 5: Demo
        print("\n5️⃣  Running demo...")
        detector = RoadDamageDetector()
        detector.demo()

        print("\n" + "=" * 60)
        print("✅ PIPELINE COMPLETE!")
        print("=" * 60)

        return

    # Individual tasks
    if args.setup:
        from data_manager import main as setup_main
        sys.argv = [sys.argv[0]]
        if args.symlinks:
            sys.argv.append("--symlinks")
        setup_main()

    if args.analyze:
        from dataset_analyzer import main as analyze_main
        sys.argv = [sys.argv[0]]
        analyze_main()

    if args.train:
        from model_trainer import main as train_main
        sys.argv = [sys.argv[0]]
        train_main()

    if args.submit:
        from submission_generator import main as submit_main
        sys.argv = [sys.argv[0]]
        submit_main()

    if args.demo:
        from inference import main as demo_main
        sys.argv = [sys.argv[0]]
        demo_main()

    if args.verify:
        from data_manager import DatasetManager
        manager = DatasetManager()
        manager.verify_source_structure()

    # If no arguments provided
    if not any(vars(args).values()):
        print("\nPlease specify a task. Use --help for options.")
        print("\nQuick start:")
        print("  python main.py --all       # Run complete pipeline")
        print("  python main.py --setup     # Setup dataset first")
        print("  python main.py --verify    # Verify dataset structure")


if __name__ == "__main__":
    main()