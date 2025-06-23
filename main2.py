import os
import io
import asyncio
from typing import List, Optional

import torch
import torchaudio
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.websockets import WebSocketState  # <--- ADD THIS IMPORT
from fastapi.responses import Response
from pydantic import BaseModel
import uvicorn

# Set thread settings for PyTorch for potentially better performance
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from generator import Generator, Segment, load_csm_1b

# --- Global State ---
app = FastAPI(
    title="CSM Streaming API",
    description="An API for generating speech using the CSM model with streaming and voice cloning capabilities.",
    version="1.0.0"
)

# Will be initialized on startup
generator: Optional[Generator] = None
# Stores the audio context for generation (e.g., a cloned voice)
reference_segments: List[Segment] = []


# --- Pydantic Models for API validation ---
class GenerateRequest(BaseModel):
    text: str
    speaker: int = 0
    max_audio_length_ms: int = 90_000
    temperature: float = 0.1
    topk: int = 40

class ContextResponse(BaseModel):
    num_segments: int
    segments: List[dict]


# --- FastAPI Events ---
@app.on_event("startup")
async def startup_event():
    """Load the CSM model on application startup."""
    global generator
    print("Loading CSM model...")
    # Using the default load function which pulls from Hugging Face Hub.
    # This will also perform a warmup for faster first-generation.
    generator = load_csm_1b(device="cuda" if torch.cuda.is_available() else "cpu")
    print("CSM model loaded successfully.")


# --- Helper Functions ---
def _process_uploaded_audio(file: UploadFile, sample_rate: int) -> torch.Tensor:
    """Reads and resamples an uploaded audio file."""
    audio_bytes = file.file.read()
    # Support for various audio formats like mp3 and wav
    audio_tensor, sr = torchaudio.load(io.BytesIO(audio_bytes))

    # Resample if necessary
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sample_rate)
        audio_tensor = resampler(audio_tensor)

    # Convert to mono by averaging channels if stereo
    if audio_tensor.shape[0] > 1:
        audio_tensor = torch.mean(audio_tensor, dim=0, keepdim=True)

    return audio_tensor.squeeze(0)


# --- API Endpoints ---
@app.get("/", summary="Check API status")
async def root():
    """Returns a simple message to confirm the API is running."""
    return {"message": "CSM Streaming API is running."}


@app.post("/context", summary="Set context from an audio file (Voice Clone)")
async def set_context_from_file(
    text: str = Form(...),
    speaker: int = Form(0),
    file: UploadFile = File(...)
):
    """
    Sets the generation context from a single audio file, effectively cloning the voice.
    This will replace any existing context.
    """
    global reference_segments
    audio_tensor = _process_uploaded_audio(file, generator.sample_rate)

    # Clear existing segments and set the new one
    reference_segments = [Segment(text=text, speaker=speaker, audio=audio_tensor)]

    return {"status": "success", "message": f"Context set from '{file.filename}'. Ready for generation."}


@app.put("/context", summary="Add a segment to the context")
async def add_to_context(
    text: str = Form(...),
    speaker: int = Form(0),
    file: UploadFile = File(...)
):
    """
    Adds an audio segment to the current generation context.
    Useful for building conversational context.
    """
    global reference_segments
    audio_tensor = _process_uploaded_audio(file, generator.sample_rate)
    reference_segments.append(Segment(text=text, speaker=speaker, audio=audio_tensor))

    return {"status": "success", "message": f"Added '{file.filename}' to context. Total segments: {len(reference_segments)}"}


@app.get("/context", response_model=ContextResponse, summary="Get current context")
async def get_context():
    """
    Retrieves information about the currently loaded context segments.
    """
    segments_info = [
        {"text": seg.text, "speaker": seg.speaker, "audio_duration_ms": len(seg.audio) / generator.sample_rate * 1000}
        for seg in reference_segments
    ]
    return {"num_segments": len(reference_segments), "segments": segments_info}


@app.delete("/context", summary="Clear all context")
async def clear_context():
    """
    Clears all loaded context segments.
    """
    global reference_segments
    reference_segments.clear()
    return {"status": "success", "message": "All context has been cleared."}


@app.post("/generate/file", summary="Generate a complete audio file")
async def generate_file(req: GenerateRequest):
    """
    Generates a complete audio utterance and returns it as a WAV file.
    This endpoint uses internal streaming for performance but waits for the full audio to be generated before responding.
    """
    audio_tensor = generator.generate(
        text=req.text,
        speaker=req.speaker,
        context=reference_segments,
        max_audio_length_ms=req.max_audio_length_ms,
        temperature=req.temperature,
        topk=req.topk,
        stream=True  # Use internal streaming for faster processing
    )

    # Save to an in-memory buffer
    buffer = io.BytesIO()
    torchaudio.save(buffer, audio_tensor.unsqueeze(0).cpu(), generator.sample_rate, format="wav")
    buffer.seek(0)

    return Response(content=buffer.getvalue(), media_type="audio/wav")


@app.websocket("/generate/stream")
async def generate_stream_ws(websocket: WebSocket):
    """
    Low-level streaming endpoint.
    Client sends a JSON request, and the server streams back raw audio chunks.

    **Client -> Server Message Format:**
    ```json
    {
      "text": "Your text here...",
      "speaker": 0,
      "max_audio_length_ms": 90000,
      "temperature": 0.7,
      "topk": 40
    }
    ```

    **Server -> Client Message Format:**
    - Raw audio chunks as binary messages (float32 bytes).
    - A final text message "EOS" (End Of Stream) when generation is complete.
    """
    await websocket.accept()
    try:
        # Wait for the generation request from the client
        config_data = await websocket.receive_json()
        req = GenerateRequest(**config_data)

        # Generate audio and stream chunks
        for audio_chunk in generator.generate_stream(
            text=req.text,
            speaker=req.speaker,
            context=reference_segments,
            max_audio_length_ms=req.max_audio_length_ms,
            temperature=req.temperature,
            topk=req.topk,
        ):
            # The chunk is a torch.Tensor on CPU, convert to bytes
            chunk_bytes = audio_chunk.numpy().astype(np.float32).tobytes()
            await websocket.send_bytes(chunk_bytes)

        # Signal end of stream
        await websocket.send_text("EOS")

    except WebSocketDisconnect:
        print("Client disconnected.")
    except Exception as e:
        print(f"An error occurred in the websocket: {e}")
        await websocket.close(code=1011, reason=str(e))
    finally:
        # This was the line causing the error
        if websocket.client_state is not WebSocketState.DISCONNECTED:
            await websocket.close()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)