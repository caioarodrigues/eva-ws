import json
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from ml.utils import clean_text
from domain.entities import (
    ITextProcessor,
    ProcessTextResponse,
    Action,
    Intent,
    Entity,
    RefinedTextResponse,
)

import joblib
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


class TextProcessor(ITextProcessor):
    """
    Classe principal para processamento, treinamento e inferência de intenções em texto.
    """

    def __init__(
        self,
        model_path: str = "ml_models/text_classifier.pkl",
        train_data_path: str = "ml/data/train_data.json",
    ):
        self.vectorizer = TfidfVectorizer()
        self.intent_classifier = MLPClassifier(
            hidden_layer_sizes=(16, 256),
            max_iter=100,
            random_state=42,
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.25,
            tol=1e-4,
            learning_rate="invscaling",
            learning_rate_init=0.0045,
            shuffle=True,
            solver="adam",
        )
        self.action_classifier = MLPClassifier(
            hidden_layer_sizes=(64, 256),
            max_iter=100,
            random_state=42,
            early_stopping=True,
            n_iter_no_change=5,
            validation_fraction=0.3,
            tol=1e-4,
            learning_rate="constant",
            learning_rate_init=0.005,
            shuffle=True,
            solver="adam",
        )
        self.model_path = model_path
        self.intent_action_map = {}
        self.entities_examples = {}
        self.is_trained = False
        self.train_data_path = train_data_path

    # -------------------------------------------------------------------------
    # CARREGAMENTO DE DADOS
    # -------------------------------------------------------------------------
    def load_data(self, file_path: str):
        """
        Carrega dados do JSON e constrói o mapa intent->action e entidades.
        Retorna listas: textos, intenções e ações.
        """
        with open(file_path, "r") as f:
            data = json.load(f)

        texts = [clean_text(item["text"]) for item in data["text_examples"]]
        intents = [item["intent"] for item in data["text_examples"]]
        actions = [item["action"] for item in data["text_examples"]]

        # Mapeia intent -> ações possíveis
        for item in data["text_examples"]:
            intent = item["intent"]
            action = item["action"]
            if intent not in self.intent_action_map:
                self.intent_action_map[intent] = set()
            self.intent_action_map[intent].add(action)

        # Carrega exemplos de entidades
        self.entities_examples = data.get("entities_examples", {})

        return texts, intents, actions

    # -------------------------------------------------------------------------
    # TREINAMENTO DO MODELO
    # -------------------------------------------------------------------------
    def train(self, data_path: Optional[str] = None) -> None:
        """
        Treina dois modelos: um para intenção e outro para ação, usando os mesmos dados base.
        """
        if not data_path:
            data_path = self.train_data_path

        texts, intents, actions = self.load_data(data_path)
        # --- Codificação dos rótulos ---
        intent_encoder = LabelEncoder()
        action_encoder = LabelEncoder()

        y_intent_encoded = intent_encoder.fit_transform(intents)
        y_action_encoded = action_encoder.fit_transform(actions)

        # Usa o mesmo split para ambos os modelos, mantendo correspondência entre textos, intents e actions
        (
            X_train,
            X_test,
            y_train_intent,
            y_test_intent,
            y_train_action,
            y_test_action,
        ) = train_test_split(
            texts, y_intent_encoded, y_action_encoded, test_size=0.3, random_state=42
        )

        # Vetorizando os textos
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        # Treinando os modelos de intenção e ação
        self.intent_classifier.fit(X_train_vec, y_train_intent)
        self.action_classifier.fit(X_train_vec, y_train_action)

        y_pred_intent = self.intent_classifier.predict(X_test_vec)
        acc_intent = accuracy_score(y_test_intent, y_pred_intent)

        y_pred_action = self.action_classifier.predict(X_test_vec)
        acc_action = accuracy_score(y_test_action, y_pred_action)

        self.intent_encoder = intent_encoder
        self.action_encoder = action_encoder
        self.is_trained = True

        print(
            f"\nAcurácias INTENÇÃO: {acc_intent * 100:.2f}%, AÇÃO: {acc_action * 100:.2f}%"
        )
        print(f"Épocas utilizadas INTENÇÃO: {self.intent_classifier.n_iter_}")
        print(f"Épocas utilizadas AÇÃO: {self.action_classifier.n_iter_}")

        if min(acc_intent, acc_action) >= 0.70:
            self.is_trained = True
        else:
            print("Acurácia abaixo de 70%. Tente adicionar mais amostras.")

    # -------------------------------------------------------------------------
    # CARREGAMENTO DO MODELO SALVO
    # -------------------------------------------------------------------------
    def load_model(
        self, model_path: Optional[str] = "ml_models/text_classifier.pkl"
    ) -> None:
        """
        Carrega o modelo treinado salvo em disco.
        """
        print("Carregando modelo salvo...")

        # if model_path:

        self.model_path = model_path
        model_data = joblib.load(self.model_path)
        self.vectorizer = model_data["vectorizer"]
        self.intent_classifier = model_data["classifier"]
        self.action_classifier = model_data["action_classifier"]
        self.intent_action_map = model_data["intent_action_map"]
        self.entities_examples = model_data["entities_examples"]
        self.is_trained = True  # remover para persistir no disco
        self.intent_encoder = model_data.get("intent_encoder", None)
        self.action_encoder = model_data.get("action_encoder", None)

    # -------------------------------------------------------------------------
    # DETECÇÃO DE ENTIDADES
    # -------------------------------------------------------------------------
    def detect_entities(self, text: str):
        """
        Varre o texto e identifica se há entidades conhecidas no texto.
        Retorna uma lista de entidades encontradas.
        """
        found_entities = []
        text_lower = text.lower()

        for entity_type, entity_values in self.entities_examples.items():
            for val in entity_values:
                # Busca por ocorrência exata ou parcial (ex: "light", "lights")
                if re.search(rf"\b{re.escape(val.lower())}\b", text_lower):
                    found_entities.append({"type": entity_type, "value": val})

        return found_entities

    def process_text(self, text: str):
        """
        Recebe uma string e retorna o dicionário no formato:
        {
            "text_received": str,
            "intent": [{"value": str, "prob": float}],
            "actions": [{"value": str, "prob": float}],
            "entities": [dict]
        }
        """
        if not self.is_trained:
            self.train(self.train_data_path)
            # self.load_model()

        intent_labels = self.intent_encoder.inverse_transform(
            self.intent_classifier.classes_
        )
        action_labels = self.action_encoder.inverse_transform(
            self.action_classifier.classes_
        )
        processed_text = clean_text(text)
        vec = self.vectorizer.transform([processed_text])

        # --- Intenções ---
        intent_probs = self.intent_classifier.predict_proba(vec)[0]
        # intent_labels = self.intent_classifier.classes_
        intents_with_probs = sorted(
            [
                {"value": lbl, "prob": round(float(prob), 3)}
                for lbl, prob in zip(intent_labels, intent_probs)
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )

        # --- Ações ---
        action_probs = self.action_classifier.predict_proba(vec)[0]
        # action_labels = self.action_classifier.classes_
        actions_with_probs = sorted(
            [
                {"value": lbl, "prob": round(float(prob), 3)}
                for lbl, prob in zip(action_labels, action_probs)
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )

        # --- Entidades ---
        entities_found = self.detect_entities(text)

        # --- Regras de coerência ---
        top_intent = intents_with_probs[0]["value"]

        if top_intent == "control_device":
            has_on = any(
                "on" in text.lower() for word in ["on", "activate", "start", "enable"]
            )
            has_off = any(
                "off" in text.lower()
                for word in ["off", "deactivate", "stop", "disable", "shut"]
            )
            actions_with_probs = [
                a
                for a in actions_with_probs
                if not (
                    has_on
                    and a["value"] == "turn_off"
                    or has_off
                    and a["value"] == "turn_on"
                )
            ]
        elif top_intent == "control_playback":
            actions_with_probs = actions_with_probs[:1]

        intents = sorted(
            intents_with_probs, key=lambda intent: intent["prob"], reverse=True
        )
        actions = sorted(
            actions_with_probs, key=lambda action: action["prob"], reverse=True
        )

        intents[0]["value"] = str(intents[0]["value"])
        actions[0]["value"] = str(actions[0]["value"])
        intents_response: List[Intent] = [intents[0]]  # type: ignore
        actions_response: List[Action] = [actions[0]]  # type: ignore

        response: ProcessTextResponse = ProcessTextResponse(
            text_received=text,
            intent=intents_response,
            action=actions_response,
            entities=entities_found,
        )

        return response

    def get_refined_processed_text(
        self, processed_text: ProcessTextResponse
    ) -> RefinedTextResponse:
        intent = processed_text.intent[0]["value"]  # type: ignore
        action = processed_text.action[0]["value"]  # type: ignore
        entities = list(map(lambda e: str(e["value"]), processed_text.entities))  # type: ignore

        return RefinedTextResponse(intent=intent, action=action, entities=entities)
