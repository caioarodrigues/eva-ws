from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List, Dict, TypedDict, Tuple
from abc import ABC, abstractmethod

type TextValue = str
type ActionValue = str
type IntentValue = str


@dataclass
class Entity:
    type: str
    value: str


@dataclass
class Intent:
    value: str
    prob: float


@dataclass
class Action:
    value: str
    prob: float


@dataclass
class ProcessTextResponse:
    text_received: str
    intent: List[Intent]
    action: List[Action]
    entities: List[Entity]


@dataclass
class RefinedTextResponse:
    intent: str
    action: str
    entities: List[str]


class IAudioProcessor(ABC):
    @staticmethod
    def normalize_audio_data(audio_data: bytes) -> bytes:
        pass


class IVoskAdapter(ABC):
    @abstractmethod
    def accept_audio(self, audio_chunk: bytes) -> bool:
        pass

    @abstractmethod
    def get_partial_result(self) -> str:
        pass

    @abstractmethod
    def get_result(self) -> str:
        pass

    @abstractmethod
    def get_final_result(self) -> str:
        pass


class ITextProcessor(ABC):
    @abstractmethod
    def load_data(
        self, file_path: str
    ) -> Tuple[List[TextValue], List[IntentValue], List[ActionValue]]:
        pass

    @abstractmethod
    def train(self, data_path: str) -> None:
        pass

    @abstractmethod
    def load_model(self, model_path: Optional[str] = None) -> None:
        pass

    @abstractmethod
    def process_text(self, text: str) -> ProcessTextResponse:
        pass

    @abstractmethod
    def detect_entities(self, text: str) -> List[Entity]:
        pass


@dataclass
class RecognizedSpeech:
    text: str
    confidence: float = 0.0
    timestamp: datetime = datetime.now()
    is_final: bool = False

    @property
    def is_empty(self) -> bool:
        """Check if the recognized text is empty."""
        return not bool(self.text.strip())


@dataclass
class Command:
    intent: str
    entities: List[str]
    action: str
    confidence: Optional[float]

    def to_dict(self) -> Dict[str, str]:
        return {
            "intent": self.intent,
            "entities": self.entities,
            "action": self.action,
            "confidence": self.confidence,
        }
