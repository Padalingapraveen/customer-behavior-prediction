"""Execute retail transaction loading, validation and cleaning."""

from src.data.cleaner import (
    clean_dataset,
    save_cleaned_datasets,
)
from src.data.loader import load_dataset
from src.data.validator import (
    inspect_dataset,
    validate_dataset,
)
from src.utils.logger import configure_logging, get_logger


logger = get_logger(__name__)


def main() -> None:
    """Run the reproducible transaction preprocessing pipeline."""

    configure_logging()

    logger.info("Starting retail data pipeline")

    try:

        # Stage 1: Load original transaction records
        df = load_dataset()

        # Stage 2: Validate original data
        validate_dataset(df)

        # Stage 3: Inspect original data
        inspect_dataset(df)

        # Stage 4: Clean and prepare analysis datasets
        (
            master_data,
            customer_data,
            product_data,
            summary,
        ) = clean_dataset(df)

        # Stage 5: Save intermediate datasets
        save_cleaned_datasets(
            master_data,
            customer_data,
            product_data,
            summary,
        )

        logger.info(
            "Retail data pipeline completed successfully"
        )

    except Exception:

        logger.exception(
            "Retail data pipeline failed"
        )

        raise


if __name__ == "__main__":
    main()