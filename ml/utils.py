from typing import List
import json, re


def get_train_data():
    try:
        with open("notebooks/ml/train_data.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            return data["text_examples"]
    except Exception as e:
        raise Exception(f"Error loading training data: {e}")


def get_entities_data():
    try:
        with open("notebooks/ml/train_data.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            return data["entities_examples"]
    except Exception as e:
        raise Exception(f"Error loading entities data: {e}")


def clean_text(text: str) -> str:
    """
    Limpa o texto removendo caracteres especiais, múltiplos espaços e convertendo para minúsculas.
    """
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()
