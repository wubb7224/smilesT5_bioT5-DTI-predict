import os
import uuid
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

from config import (
    XGB_MODEL_PATH,
    LGB_MODEL_PATH,
    ENSEMBLE_CONFIG_PATH,
    SMILES_T5_PATH,
    BIOT5_PATH,
    DEFAULT_XGB_WEIGHT,
    DEFAULT_LGB_WEIGHT,
    DEFAULT_THRESHOLD,
    SMILES_MAX_LENGTH,
    PROTEIN_MAX_LENGTH,
    OUTPUT_DIR,
)


class DTIPredictor:
    """Drug-target interaction predictor for raw SMILES + protein sequence input."""

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_xgb = None
        self.model_lgb = None
        self.smiles_tokenizer = None
        self.smiles_model = None
        self.protein_tokenizer = None
        self.protein_model = None

        self.xgb_weight = DEFAULT_XGB_WEIGHT
        self.lgb_weight = DEFAULT_LGB_WEIGHT
        self.threshold = DEFAULT_THRESHOLD

        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def load_all(self):
        self.load_classifiers()
        self.load_feature_extractors()

    def _check_file(self, path, name):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {name}: {path}. Please place the required file in this path."
            )

    def _check_dir(self, path, name):
        if not os.path.isdir(path) or len(os.listdir(path)) == 0:
            raise FileNotFoundError(
                f"Missing {name}: {path}. Please place the HuggingFace model folder in this path."
            )

    def load_classifiers(self):
        self._check_file(XGB_MODEL_PATH, "XGBoost model")
        self._check_file(LGB_MODEL_PATH, "LightGBM model")

        self.model_xgb = joblib.load(XGB_MODEL_PATH)
        self.model_lgb = joblib.load(LGB_MODEL_PATH)

        if os.path.exists(ENSEMBLE_CONFIG_PATH):
            config = joblib.load(ENSEMBLE_CONFIG_PATH)
            self.xgb_weight = float(config.get("xgb_weight", self.xgb_weight))
            self.lgb_weight = float(config.get("lgb_weight", self.lgb_weight))
            self.threshold = float(config.get("threshold", self.threshold))

    def load_feature_extractors(self):
        self._check_dir(SMILES_T5_PATH, "SMILES-T5 feature extractor")
        self._check_dir(BIOT5_PATH, "BioT5+ feature extractor")

        self.smiles_tokenizer = AutoTokenizer.from_pretrained(SMILES_T5_PATH)
        self.smiles_model = AutoModel.from_pretrained(SMILES_T5_PATH).to(self.device)
        self.smiles_model.eval()

        self.protein_tokenizer = AutoTokenizer.from_pretrained(BIOT5_PATH)
        self.protein_model = AutoModel.from_pretrained(BIOT5_PATH).to(self.device)
        self.protein_model.eval()

    @staticmethod
    def _mean_pooling(hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
        summed = torch.sum(hidden_states * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    @staticmethod
    def _encoder_hidden(model, inputs):
        with torch.no_grad():
            outputs = model(**inputs)
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        if hasattr(outputs, "encoder_last_hidden_state"):
            return outputs.encoder_last_hidden_state
        raise ValueError("Unable to obtain encoder hidden states from the feature extractor.")

    def _extract_feature(self, text, tokenizer, model, max_length):
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        hidden = self._encoder_hidden(model, inputs)
        feature = self._mean_pooling(hidden, inputs["attention_mask"])
        return feature.detach().cpu().numpy()[0].astype(np.float32)

    def extract_joint_feature(self, smiles, protein):
        if not smiles or not str(smiles).strip():
            raise ValueError("SMILES cannot be empty.")
        if not protein or not str(protein).strip():
            raise ValueError("Protein sequence cannot be empty.")

        drug_feature = self._extract_feature(
            str(smiles).strip(),
            self.smiles_tokenizer,
            self.smiles_model,
            SMILES_MAX_LENGTH,
        )
        target_feature = self._extract_feature(
            str(protein).strip(),
            self.protein_tokenizer,
            self.protein_model,
            PROTEIN_MAX_LENGTH,
        )
        joint = np.concatenate([drug_feature, target_feature], axis=0).astype(np.float32)
        return joint

    def predict_feature_matrix(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        p_xgb = self.model_xgb.predict_proba(X)[:, 1]
        p_lgb = self.model_lgb.predict_proba(X)[:, 1]
        p_ensemble = self.xgb_weight * p_xgb + self.lgb_weight * p_lgb
        pred_label = (p_ensemble >= self.threshold).astype(int)

        return pd.DataFrame({
            "P_XGBoost": p_xgb,
            "P_LightGBM": p_lgb,
            "P_Ensemble": p_ensemble,
            "Pred_Label": pred_label,
        })

    def predict_one(self, smiles, protein):
        joint = self.extract_joint_feature(smiles, protein)
        result = self.predict_feature_matrix(joint).iloc[0].to_dict()
        return {
            "p_xgb": round(float(result["P_XGBoost"]), 6),
            "p_lgb": round(float(result["P_LightGBM"]), 6),
            "p_ensemble": round(float(result["P_Ensemble"]), 6),
            "label": int(result["Pred_Label"]),
            "threshold": self.threshold,
        }

    def predict_csv(self, csv_file):
        df = pd.read_csv(csv_file)
        if "SMILES" not in df.columns or "Protein" not in df.columns:
            raise ValueError("CSV must contain columns: SMILES and Protein.")

        features = []
        for _, row in df.iterrows():
            features.append(self.extract_joint_feature(row["SMILES"], row["Protein"]))

        X = np.vstack(features)
        pred_df = self.predict_feature_matrix(X)
        output_df = pd.concat([df.reset_index(drop=True), pred_df], axis=1)

        out_name = f"dti_prediction_{uuid.uuid4().hex[:10]}.csv"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        output_df.to_csv(out_path, index=False, encoding="utf-8-sig")

        return {
            "rows": int(len(output_df)),
            "positive": int((output_df["Pred_Label"] == 1).sum()),
            "negative": int((output_df["Pred_Label"] == 0).sum()),
            "file_name": out_name,
            "file_path": out_path,
        }


predictor = DTIPredictor()
