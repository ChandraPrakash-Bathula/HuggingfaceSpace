import gradio as gr
import torch
from torchvision import transforms
from model import MNIST_CNN
from PIL import Image

# Load model
model = MNIST_CNN()
model.load_state_dict(torch.load("mnist_cnn_weights.pth", map_location="cpu"))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def predict(image):
    image = Image.fromarray(image).convert("L")
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    return {str(i): float(probs[0][i]) for i in range(10)}

# UI
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Draw or Upload a Digit"),
    outputs=gr.Label(num_top_classes=3),
    title="MNIST CNN Demo",
    description="Draw a digit (0–9) and the CNN will predict it."
)

interface.launch()