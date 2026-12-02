"""Backward-compatible entry point for the Bi-GRU history imputer trainer.

The maintained implementation lives in :mod:`src.train_bigru_imputer`. This
module preserves the command and imports used by the earlier weather-masking
branch without duplicating the training pipeline.
"""

from src.train_bigru_imputer import (
    demonstrate_imputation,
    main,
    train_bigru_imputer,
    train_imputer,
)

__all__ = [
    "demonstrate_imputation",
    "main",
    "train_bigru_imputer",
    "train_imputer",
]


if __name__ == "__main__":
    main()
