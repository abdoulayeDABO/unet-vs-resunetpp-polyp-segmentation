"""Polyp segmentation demo: ResNet34-UNet++ trained on Kvasir-SEG."""
from pathlib import Path

import spaces  # keep before torch (required by ZeroGPU)
import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.nn.functional import interpolate

# Config
REPO_ID = "layeda/resunetpp-polyp"
FILENAME = "resunetpp.pth"
IMG_SIZE = 128  # same size as during training
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# pairs examples/img_N.jpg with examples/mask_N.jpg
EXAMPLES = sorted(str(p) for p in Path("examples").glob("img_*.jpg"))

# overlay colors
GREEN = (0, 220, 100)   # correct: predicted and annotated
RED = (255, 60, 60)     # false positive: predicted only
BLUE = (50, 120, 255)   # missed: annotated only
YELLOW = (255, 210, 0)  # prediction without ground truth

LEGEND_COMPARE = [(GREEN, "Correct"), (RED, "False positive"), (BLUE, "Missed")]
LEGEND_PREDICT = [(YELLOW, "Predicted polyp")]


# Model
def load_model() -> torch.nn.Module:
    """Download the weights and build the network."""
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    weights = hf_hub_download(REPO_ID, FILENAME)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval().to("cuda")


model = load_model()


def preprocess(image: Image.Image) -> torch.Tensor:
    """Resize and normalize an RGB image into a 1x3xHxW tensor."""
    resized = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = torch.from_numpy(np.array(resized)).permute(2, 0, 1).unsqueeze(0)
    return (x.float() / 255 - MEAN) / STD


@spaces.GPU
def predict_mask(image: Image.Image, threshold: float) -> np.ndarray:
    """Return a boolean polyp mask at the original image size."""
    with torch.inference_mode():
        logits = model(preprocess(image).to("cuda"))
        logits = interpolate(
            logits,
            size=image.size[::-1],  # PIL (W, H) -> torch (H, W)
            mode="bilinear",
            align_corners=False,
        )
        probabilities = torch.sigmoid(logits)[0, 0]
        return (probabilities > threshold).cpu().numpy()


# Metrics and drawing
def compute_scores(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Return (Dice, IoU) for two boolean masks. Both empty counts as 1."""
    intersection = (pred & truth).sum()
    total = pred.sum() + truth.sum()
    if total == 0:
        return 1.0, 1.0
    return 2 * intersection / total, intersection / (total - intersection)


def paint(overlay: np.ndarray, region: np.ndarray, color: tuple) -> None:
    """Blend a color into the selected pixels (in place)."""
    blended = 0.5 * overlay[region] + 0.5 * np.array(color)
    overlay[region] = blended.astype(np.uint8)


def legend_html(items: list) -> str:
    """Build pill badges with colored dots."""
    pills = "".join(
        f'<span class="pill"><i style="background:rgb{color}"></i>{label}</span>'
        for color, label in items
    )
    return f'<div class="pills">{pills}</div>'


def kpi_html(values: list) -> str:
    """Build metric cards from (label, value) pairs."""
    cards = "".join(
        f'<div class="kpi"><b>{value}</b><span>{label}</span></div>'
        for label, value in values
    )
    return f'<div class="kpis">{cards}</div>'


# Callbacks
def show_prediction(overlay: np.ndarray, pred: np.ndarray):
    """Overlay the prediction alone (no ground truth)."""
    paint(overlay, pred, YELLOW)
    summary = kpi_html([("Predicted polyp area", f"{pred.mean():.1%}")])
    return Image.fromarray(overlay), legend_html(LEGEND_PREDICT), summary


def show_comparison(overlay: np.ndarray, pred: np.ndarray, truth: np.ndarray):
    """Overlay the prediction against the ground truth, with scores."""
    paint(overlay, pred & truth, GREEN)
    paint(overlay, pred & ~truth, RED)
    paint(overlay, ~pred & truth, BLUE)
    dice, iou = compute_scores(pred, truth)
    summary = kpi_html([("Dice score", f"{dice:.3f}"), ("IoU score", f"{iou:.3f}")])
    return Image.fromarray(overlay), legend_html(LEGEND_COMPARE), summary


def segment(image: Image.Image, truth: Image.Image, threshold: float):
    """Segment the image and compare with the ground truth if provided."""
    if image is None:
        raise gr.Error("Please upload an image first.")

    image = image.convert("RGB")
    pred = predict_mask(image, threshold)
    overlay = np.array(image)

    if truth is None:
        return show_prediction(overlay, pred)

    truth = truth.convert("L").resize(image.size, Image.NEAREST)
    return show_comparison(overlay, pred, np.array(truth) > 127)


def load_example(index: int):
    """Load the clicked image and keep its mask hidden in memory."""
    path = Path(EXAMPLES[index])
    mask_path = path.with_name(path.name.replace("img_", "mask_"))
    truth = Image.open(mask_path).copy() if mask_path.exists() else None
    return Image.open(path).convert("RGB"), truth


# Interface
CSS = """
/* Theme */
:root,
.dark,
.gradio-container {
    --body-background-fill: #0B1120;
    --background-fill-primary: #131C31;
    --background-fill-secondary: #0F172A;
    --block-background-fill: #131C31;
    --block-border-color: #1E293B;
    --border-color-primary: #1E293B;
    --block-radius: 12px;
    --body-text-color: #E2E8F0;
    --body-text-color-subdued: #94A3B8;
    --block-label-text-color: #94A3B8;
    --block-title-text-color: #94A3B8;
    --block-label-background-fill: #131C31;
    --input-background-fill: #0F172A;
    --slider-color: #14B8A6;
    --color-accent: #14B8A6;
    --button-primary-background-fill: #14B8A6;
    --button-primary-background-fill-hover: #0D9488;
    --button-primary-text-color: #042F2E;
    --button-primary-border-color: #14B8A6;
}

body,
.gradio-container {
    background: #0B1120 !important;
    font-family: Inter, system-ui, sans-serif !important;
}

.gradio-container {
    width: 95% !important;
    max-width: 1280px !important;
    margin: auto !important;
    padding: 12px 16px !important;
}

footer {
    display: none !important;
}

/* Header */
.top {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 4px;
    margin-bottom: 12px;
}

.top h1 {
    font-size: 22px;
    margin: 0;
    color: #F1F5F9;
}

.top a {
    color: #2DD4BF;
}

.meta {
    font-size: 13px;
    color: #94A3B8;
}

.warn {
    display: inline-block;
    margin-top: 2px;
    padding: 2px 10px;
    border-radius: 99px;
    font-size: 12px;
    background: #451A03;
    color: #FCD34D;
}

/* Layout: two equal columns */
#images-row,
#controls-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 16px !important;
}

#images-row > div,
#controls-row > div {
    flex: 1 1 50% !important;
    min-width: 0 !important;
}

#controls-row {
    align-items: stretch !important;
    margin-top: 8px;
}

#run {
    width: 100% !important;
    max-width: none !important;
}

/* Legend and scores */
.pills,
.kpis {
    display: flex;
    justify-content: center;
    gap: 8px;
    height: 100%;
}

.pill {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 2px 10px;
    border: 1px solid #1E293B;
    border-radius: 99px;
    font-size: 12px;
    color: #94A3B8;
}

.pill i {
    width: 9px;
    height: 9px;
    border-radius: 50%;
}

.kpi {
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    text-align: center;
    padding: 8px;
    border-radius: 12px;
    background: #131C31;
    border: 1px solid #1E293B;
}

.kpi b {
    display: block;
    font-size: 24px;
    color: #2DD4BF;
}

.kpi span {
    font-size: 11px;
    text-transform: uppercase;
    color: #94A3B8;
}

/* Examples */
#examples {
    border: none !important;
    background: transparent !important;
    padding: 4px 0 !important;
    box-shadow: none !important;
    margin-top: 12px;
}

#examples .gallery,
#examples .samples {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 10px !important;
    padding: 6px !important;
}

#examples button {
    padding: 4px !important;
    border: none !important;
    background: transparent !important;
    flex: 1 1 90px !important;
    max-width: 140px !important;
    cursor: pointer !important;
}

#examples img {
    width: 100% !important;
    height: 72px !important;
    object-fit: cover;
    border-radius: 8px;
    display: block;
    cursor: pointer !important;
}
"""

HEADER = f"""<style>{CSS}</style>
<div class="top">
  <h1>Polyp Segmentation in Colonoscopy Images</h1>
  <div class="meta">ResNet34-UNet++ | Kvasir-SEG | Test Dice: <b>0.856</b> |
    <a href="https://huggingface.co/{REPO_ID}" target="_blank">Model card</a></div>
  <span class="warn">Research demo, not for diagnosis</span>
</div>"""


def build_demo() -> gr.Blocks:
    """Assemble the layout and connect the events."""
    with gr.Blocks(title="Polyp Segmentation") as demo:
        gr.HTML(HEADER)
        truth_mask = gr.State(None)  # never displayed

        with gr.Row(elem_id="images-row"):
            with gr.Column():
                input_image = gr.Image(type="pil", label="Colonoscopy image", height=280)
                run = gr.Button("Segment", variant="primary", size="sm", elem_id="run")
            with gr.Column():
                output_image = gr.Image(label="Prediction", height=280)
                legend = gr.HTML(legend_html(LEGEND_COMPARE))

        with gr.Row(equal_height=True, elem_id="controls-row"):
            threshold = gr.Slider(0.1, 0.9, value=0.5, step=0.05,
                                  label="Decision threshold")
            summary = gr.HTML(kpi_html([("Dice score", "–"), ("IoU score", "–")]))

        inputs = [input_image, truth_mask, threshold]
        outputs = [output_image, legend, summary]

        # a new upload must not keep the mask of the previous image
        input_image.upload(lambda: None, outputs=truth_mask)
        input_image.clear(lambda: None, outputs=truth_mask)
        run.click(segment, inputs, outputs)

        if EXAMPLES:
            thumbnails = gr.Dataset(
                components=[gr.Image(type="filepath", visible=False)],
                samples=[[path] for path in EXAMPLES],
                type="index",
                label="Examples (click to test)",
                elem_id="examples",
            )
            thumbnails.click(load_example, thumbnails, [input_image, truth_mask]).then(
                segment, inputs, outputs
            )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()