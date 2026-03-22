import os
import numpy as np
from typing import Optional


class ClinicalBERTMortalityModel:
    """Bio-ClinicalBERT for mortality prediction from clinical notes.

    Uses emilyalsentzer/Bio_ClinicalBERT with a sequence classification head.
    Returns None when no notes are available (ensemble handles gracefully).
    """

    def __init__(self, model_name="emilyalsentzer/Bio_ClinicalBERT", max_length=128):
        self.model_name = model_name
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self._available = False

    def _ensure_loaded(self):
        if self.model is not None:
            return True
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=2
            )
            self.model.eval()
            self._available = True
            return True
        except Exception as e:
            print(f"ClinicalBERT not available: {e}")
            self._available = False
            return False

    @property
    def available(self) -> bool:
        return self._available

    def train(self, texts, labels, output_dir="./clinicalbert_model",
              epochs=50, batch_size=32, lr=2e-5):
        """Fine-tune ClinicalBERT on clinical notes."""
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        from transformers import Trainer, TrainingArguments
        import torch

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        )

        encodings = self.tokenizer(
            texts, padding="max_length", truncation=True, max_length=self.max_length
        )

        class TextDataset(torch.utils.data.Dataset):
            def __init__(self, enc, lab):
                self.encodings = enc
                self.labels = lab
            def __len__(self):
                return len(self.labels)
            def __getitem__(self, idx):
                item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

        dataset = TextDataset(encodings, labels)

        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=lr,
            per_device_train_batch_size=batch_size,
            num_train_epochs=epochs,
            logging_steps=100,
            report_to="none",
            save_strategy="epoch",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
        )

        trainer.train()
        self._available = True
        return self

    def predict_proba(self, text: str) -> Optional[float]:
        """Predict mortality probability from a single clinical note."""
        if text is None or not text.strip():
            return None
        if not self._ensure_loaded():
            return None

        import torch
        inputs = self.tokenizer(
            text, padding="max_length", truncation=True,
            max_length=self.max_length, return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            return float(probs[0][1])

    def predict_proba_batch(self, texts: list) -> np.ndarray:
        """Predict mortality probabilities for a batch of notes."""
        if not self._ensure_loaded():
            return np.array([])

        import torch
        inputs = self.tokenizer(
            texts, padding="max_length", truncation=True,
            max_length=self.max_length, return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            return probs[:, 1].numpy()

    def save(self, path: str):
        if self.model is not None:
            os.makedirs(path, exist_ok=True)
            self.model.save_pretrained(path)
            self.tokenizer.save_pretrained(path)

    def load(self, path: str):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.eval()
        self._available = True
        return self
