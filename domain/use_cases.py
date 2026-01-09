import json
from typing import Optional, Dict, Any
from .entities import RecognizedSpeech, Command


class SpeechRecognitionUseCase:
    """Use case for speech recognition."""

    def process_recognition_result(self, result_json: str) -> RecognizedSpeech:
        """Process a JSON result from the speech recognizer."""
        result = json.loads(result_json)

        # Handle both final and partial results
        if "text" in result:
            return RecognizedSpeech(text=result["text"], is_final=True)
        elif "partial" in result:
            return RecognizedSpeech(text=result["partial"], is_final=False)

        return RecognizedSpeech(text="", is_final=False)


class CommandExtractionUseCase:
    """Use case for extracting commands from recognized speech."""

    def extract_command(self, speech: RecognizedSpeech) -> Optional[Command]:
        """Extract a command from recognized speech."""
        if not speech.is_final:
            return None

        # This could be enhanced with more sophisticated NLP
        text = speech.text.lower()

        # Simple command mapping
        # if "turn the lights on" in text:
        #     return Command(intent="turn_on_and_off", entity="kitchen_led", action="on")
        # More commands could be added here

        return None
