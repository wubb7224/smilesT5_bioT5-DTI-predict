"""
DTI Web Predictor configuration.
Put your trained model files and feature extractor folders according to these paths.
"""

# Classifier model files
XGB_MODEL_PATH = "models/classifiers/best_model_xgb.pkl"
LGB_MODEL_PATH = "models/classifiers/best_model_lgb.pkl"
ENSEMBLE_CONFIG_PATH = "models/classifiers/ensemble_config.pkl"

# Feature extractor folders
SMILES_T5_PATH = "models/feature_extractors/smilesT5"
BIOT5_PATH = "models/feature_extractors/bioT5plus"

# Ensemble default parameters. If ensemble_config.pkl exists, these values will be overwritten.
DEFAULT_XGB_WEIGHT = 0.62
DEFAULT_LGB_WEIGHT = 0.38
DEFAULT_THRESHOLD = 0.39

# Sequence tokenizer limits. You may adjust these according to GPU/CPU memory.
SMILES_MAX_LENGTH = 256
PROTEIN_MAX_LENGTH = 1024

# Output folder for batch predictions
OUTPUT_DIR = "outputs"
