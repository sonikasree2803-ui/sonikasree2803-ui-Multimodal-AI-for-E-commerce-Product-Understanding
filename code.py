
import argparse
import torch
from PIL import Image
from transformers import (
    CLIPProcessor, CLIPModel,
    BlipProcessor, BlipForConditionalGeneration,
)

# -----------------------------
# 1. Define the category list
# -----------------------------
# In a real e-commerce system this would come from your product taxonomy
# (could be hundreds/thousands of categories — here we keep it small for demo)
CANDIDATE_CATEGORIES = [
    "sneakers / footwear",
    "men's clothing",
    "women's clothing",
    "electronics",
    "mobile phone",
    "laptop",
    "kitchen appliance",
    "furniture",
    "watch / accessory",
    "bag / luggage",
    "toy",
    "book",
]


class ProductUnderstandingPipeline:
    """
    A simple multimodal pipeline:
      CLIP  -> zero-shot category classification
      BLIP  -> natural-language description generation
    """

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFO] Using device: {self.device}")

        print("[INFO] Loading CLIP model (for category classification)...")
        self.clip_model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

        print("[INFO] Loading BLIP model (for description generation)...")
        self.blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(self.device)
        self.blip_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )

        print("[INFO] Models loaded successfully.\n")

    # ---------------------------------------------------
    # STEP A: Category classification (zero-shot via CLIP)
    # ---------------------------------------------------
    def classify_category(self, image: Image.Image, top_k: int = 3):
        inputs = self.clip_processor(
            text=CANDIDATE_CATEGORIES,
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            # image-text similarity scores -> softmax to get probabilities
            logits_per_image = outputs.logits_per_image  # shape: [1, num_categories]
            probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]

        # Rank categories by probability
        ranked = sorted(
            zip(CANDIDATE_CATEGORIES, probs), key=lambda x: x[1], reverse=True
        )
        return ranked[:top_k]

    # ---------------------------------------------------
    # STEP B: Description generation (via BLIP captioning)
    # ---------------------------------------------------
    def generate_description(self, image: Image.Image):
        inputs = self.blip_processor(image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.blip_model.generate(**inputs, max_new_tokens=40)
        caption = self.blip_processor.decode(output_ids[0], skip_special_tokens=True)
        return caption

    # ---------------------------------------------------
    # Full pipeline: run both steps and return structured output
    # ---------------------------------------------------
    def run(self, image_path: str):
        image = Image.open(image_path).convert("RGB")

        print(f"[STEP 1] Classifying product category for: {image_path}")
        top_categories = self.classify_category(image)

        print("[STEP 2] Generating product description...")
        description = self.generate_description(image)

        result = {
            "image_path": image_path,
            "predicted_category": top_categories[0][0],
            "category_confidence": float(top_categories[0][1]),
            "top_categories": [
                {"category": cat, "confidence": float(score)}
                for cat, score in top_categories
            ],
            "generated_description": description,
        }
        return result


def main():
    parser = argparse.ArgumentParser(description="Multimodal product understanding demo")
    parser.add_argument(
        "--image", type=str, required=True, help="Path to the product image"
    )
    args = parser.parse_args()

    pipeline = ProductUnderstandingPipeline()
    result = pipeline.run(args.image)

    print("\n" + "=" * 50)
    print("RESULT")
    print("=" * 50)
    print(f"Predicted Category : {result['predicted_category']} "
          f"({result['category_confidence']*100:.1f}% confidence)")
    print(f"Generated Description : {result['generated_description']}")
    print("\nTop-3 category candidates:")
    for c in result["top_categories"]:
        print(f"  - {c['category']:<25} {c['confidence']*100:.1f}%")


if __name__ == "__main__":
    main()
