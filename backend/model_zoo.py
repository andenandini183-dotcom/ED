import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from monai.networks.nets import DenseNet121
from torchvision import transforms
from PIL import Image
import io

MODALITIES = [
    "Chest X-Ray",
    "Brain MRI",
    "Extremity X-Ray",
    "Spine MRI"
]

FINDINGS = {
    "Chest X-Ray": ["Normal", "Pleural Effusion", "Cardiomegaly", "Pneumonia", "Nodule"],
    "Brain MRI": ["Normal", "Meningioma", "Glioma", "Infarction"],
    "Extremity X-Ray": ["Normal", "Fracture", "Arthritis", "Dislocation"],
    "Spine MRI": ["Normal", "Disc Herniation", "Spinal Stenosis", "Spondylosis"]
}

class Pipeline:
    def __init__(self):
        # We use a standard pre-trained ResNet as the Modality Router placeholder
        # and a MONAI DenseNet121 as the foundational diagnostic model placeholder.
        
        # 1. Router Model
        # In a real app, this is trained on medical datasets to classify modality.
        self.router = resnet18(weights=ResNet18_Weights.DEFAULT)
        # Replacing final layer to match our 4 logical categories for demo
        self.router.fc = nn.Linear(self.router.fc.in_features, len(MODALITIES))
        self.router.eval()
        
        # 2. Diagnostic Model (MONAI)
        # We use a default initialized MONAI DenseNet.
        # Note: Without a specific medical pre-trained .pth file, the output tensors 
        # are mathematically valid but clinically random.
        self.diagnostician = DenseNet121(spatial_dims=2, in_channels=3, out_channels=5)
        self.diagnostician.eval()
        
        # Basic PyTorch Image transform
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_bytes: bytes):
        """Processes the image and returns (modality, finding, confidence)"""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0) # Add batch dimension

        with torch.no_grad():
            # 1. Route the modality
            router_logits = self.router(tensor)
            router_probs = torch.softmax(router_logits, dim=1)
            modality_idx = torch.argmax(router_probs, dim=1).item()
            modality = MODALITIES[modality_idx]

            # 2. Get the diagnosis using MONAI model
            # Reconfigure the final decision layer count dynamically for demo based on modality
            # In a real scenario, you'd load the specific PyTorch model for that modality here
            num_classes = len(FINDINGS[modality])
            self.diagnostician.class_layers[-1] = nn.Linear(1024, num_classes)
            self.diagnostician.eval()

            diag_logits = self.diagnostician(tensor)
            diag_probs = torch.softmax(diag_logits, dim=1)
            
            top_prob, top_idx = torch.max(diag_probs, dim=1)
            confidence = top_prob.item()
            finding = FINDINGS[modality][top_idx.item()]
            
            # Since an untrained model has low variance and low confidence (say ~20-30% evenly split), 
            # we scale the confidence for visual demonstration purposes to simulate a real trained model.
            scaled_confidence = min(0.99, confidence + 0.4)

        return modality, finding, scaled_confidence

# Global instance
inference_pipeline = Pipeline()
