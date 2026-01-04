import streamlit as st
import torch
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image
import requests

# -----------------------
# Page config
# -----------------------
st.set_page_config(page_title="ImageNet Image Classifier", layout="centered")
st.title("ImageNet Image Classifier")
st.write("Upload any real-world image (airplane, car, animal, object).")

# -----------------------
# Device
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Load ImageNet labels
# -----------------------
@st.cache_data
def load_labels():
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    return requests.get(url).text.splitlines()

labels = load_labels()

# -----------------------
# Load pretrained model
# -----------------------
@st.cache_resource
def load_model():
    model = resnet18(weights="DEFAULT")
    model.eval()
    return model.to(device)

model = load_model()

# -----------------------
# ImageNet transforms
# -----------------------
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------
# Upload image
# -----------------------
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, class_id = probs.max(1)

    confidence = confidence.item()
    predicted_class = labels[class_id.item()]

    # -----------------------
    # Display result
    # -----------------------
    if confidence < 0.6:
        st.warning("Low confidence prediction")
    else:
        st.success(f"Prediction: **{predicted_class}**")

    st.info(f"Confidence: **{confidence * 100:.2f}%**")
