#!/usr/bin/env python
"""
Gradio web UI for DeepFake AI-Generated Music Detection.
Upload an audio file → get detection result + Grad-CAM heatmap (CNN only).
Run: python app/app.py
"""
import sys
sys.path.insert(0, ".")

import gradio as gr
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from inference import predict, MODEL_CONFIGS

DESCRIPTION = """
## DeepFake AI-Generated Music Detector
Upload a music file (WAV, MP3, FLAC) to check if it was created by AI.

| Model | Input | Grad-CAM |
|-------|-------|----------|
| CNN (ResNet-18) | Log-mel spectrogram | ✅ Available |
| Transformer (Wav2Vec2) | Raw 16 kHz waveform | ❌ Not applicable |

*Research project — COM748 MSc, Ulster University*
"""

# CNN templates — references spectrogram and heatmap
_CNN_TEMPLATES = {
    True: (
        "The CNN detected AI-generated artifacts. The Grad-CAM heatmap highlights the "
        "time-frequency regions on the mel spectrogram most indicative of synthetic generation — "
        "typically high-frequency spectral leakage above 8 kHz from neural vocoders, "
        "unnatural harmonic spacing, or overly uniform energy distribution."
    ),
    False: (
        "The CNN found no significant AI-generation artifacts. "
        "The frequency structure and temporal patterns are consistent with real human performance."
    ),
}

# Transformer templates — raw waveform, no heatmap
_TRANSFORMER_TEMPLATES = {
    True: (
        "The Wav2Vec2 transformer detected AI-generation patterns in the raw waveform. "
        "The model analyses 5 seconds of 16 kHz audio using self-supervised transformer attention "
        "to identify spectro-temporal irregularities characteristic of neural music generators."
    ),
    False: (
        "The Wav2Vec2 transformer found no AI-generation patterns in the raw waveform. "
        "The audio's spectro-temporal structure is consistent with real human performance."
    ),
}

_LOW_CONFIDENCE_NOTE = (
    "\n\n⚠️ Low confidence ({:.0f}% vs 50% threshold) — treat this result with caution. "
    "The model is uncertain on this clip; a different 5-second window may yield a different result."
)


def _make_no_heatmap_image() -> np.ndarray:
    """Return a placeholder image for models that don't support Grad-CAM."""
    fig, ax = plt.subplots(figsize=(5, 3), facecolor="#1a1a1a")
    ax.set_facecolor("#1a1a1a")
    ax.text(0.5, 0.55, "Grad-CAM not available",
            ha="center", va="center", fontsize=13, color="#aaaaaa",
            transform=ax.transAxes)
    ax.text(0.5, 0.38, "Transformer models use raw waveforms —",
            ha="center", va="center", fontsize=9, color="#666666",
            transform=ax.transAxes)
    ax.text(0.5, 0.28, "layer-level attribution is not applicable.",
            ha="center", va="center", fontsize=9, color="#666666",
            transform=ax.transAxes)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return img


def run_inference(audio_path: str, model_name: str) -> tuple:
    if audio_path is None:
        return None, None, "Please upload an audio file."

    try:
        result = predict(audio_path, model_name)
    except FileNotFoundError as e:
        return None, None, str(e)

    is_fake   = result["prob_fake"] > 0.5
    prob_fake = result["prob_fake"]
    confidence = max(prob_fake, 1.0 - prob_fake)

    label_output = {
        "AI-Generated (Fake)": prob_fake,
        "Real": result["prob_real"],
    }

    is_cnn = "resnet" in model_name.lower() or "cnn" in model_name.lower()
    templates = _CNN_TEMPLATES if is_cnn else _TRANSFORMER_TEMPLATES
    explanation = templates[is_fake]

    # Low confidence warning (within 15 pp of threshold)
    if confidence < 0.65:
        explanation += _LOW_CONFIDENCE_NOTE.format(prob_fake * 100)

    if result.get("xai_consistency") is not None:
        explanation += (
            f"\n\nXAI Consistency Score: {result['xai_consistency']:.3f} "
            "(cosine similarity between Grad-CAM and SHAP attributions)"
        )

    heatmap = result.get("gradcam_image") if is_cnn else _make_no_heatmap_image()

    return label_output, heatmap, explanation


with gr.Blocks(title="DeepFake Music Detector") as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        audio_input = gr.Audio(
            label="Upload Music File",
            type="filepath",
        )
        model_selector = gr.Radio(
            choices=list(MODEL_CONFIGS.keys()),
            value="CNN (ResNet-18)",
            label="Detection Model",
        )

    analyze_btn = gr.Button("Analyze", variant="primary")

    with gr.Row():
        label_output = gr.Label(
            label="Detection Result",
            num_top_classes=2,
        )
        heatmap_output = gr.Image(label="Grad-CAM Heatmap (CNN only — not available for Transformer)")

    explanation_output = gr.Textbox(
        label="XAI Explanation",
        lines=4,
        interactive=False,
    )

    analyze_btn.click(
        fn=run_inference,
        inputs=[audio_input, model_selector],
        outputs=[label_output, heatmap_output, explanation_output],
    )

    gr.Examples(
        examples=[
            ["data/ood_eval/fake/suno_0002e65e-c376-47d7-9825-e1a588389567.mp3"],
            ["data/ood_eval/fake/suno_0002a479-e596-4af0-951c-9bbb6496cf9d.mp3"],
            ["data/ood_eval/real/kevinmacleod_Carefree.mp3"],
            ["data/ood_eval/real/kevinmacleod_Anxiety.mp3"],
        ],
        inputs=[audio_input],
        label="Example files (Suno AI-generated vs Kevin MacLeod real)",
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
