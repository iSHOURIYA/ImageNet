"""Small desktop GUI for trying the trained captioning model on an image."""

import argparse
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch
from PIL import Image, ImageTk
from torchvision.models import Inception_V3_Weights, inception_v3

from .evaluate_features import load_model


class CaptionApp:
    def __init__(self, root, checkpoint, device):
        self.root = root
        self.device = device
        self.caption_model, self.vocab = load_model(checkpoint, device)
        self.feature_extractor, self.preprocess = self._load_feature_extractor()
        self.current_image = None
        self.photo = None

        root.title("Image Caption Generator")
        root.geometry("700x600")
        root.minsize(500, 450)

        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Image Caption Generator", font=("Arial", 20, "bold")).pack(pady=(0, 12))
        ttk.Button(frame, text="Upload image", command=self.choose_image).pack(pady=(0, 12))
        self.image_label = ttk.Label(frame, text="Choose a JPG or PNG image", anchor="center")
        self.image_label.pack(fill="both", expand=True)
        self.caption_label = ttk.Label(frame, text="", wraplength=640, justify="center", font=("Arial", 15))
        self.caption_label.pack(pady=16)
        self.status = ttk.Label(frame, text=f"Ready ({device})", foreground="#555555")
        self.status.pack()

    def _load_feature_extractor(self):
        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights, aux_logits=True)
        model.fc = torch.nn.Identity()
        model.eval().to(self.device)
        return model, weights.transforms()

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            image = Image.open(path).convert("RGB")
            preview = image.copy()
            preview.thumbnail((620, 380))
            self.photo = ImageTk.PhotoImage(preview)
            self.image_label.configure(image=self.photo, text="")
            self.status.configure(text="Generating caption...")
            self.root.update_idletasks()
            with torch.no_grad():
                feature = self.feature_extractor(self.preprocess(image).unsqueeze(0).to(self.device))
                ids = self.caption_model.decoder.generate(
                    self.caption_model.encoder(feature),
                    self.vocab.stoi["<start>"],
                    self.vocab.stoi["<end>"],
                )[0]
            caption = self.vocab.decode(ids.tolist())
            self.caption_label.configure(text=f"Caption: {caption}")
            self.status.configure(text="Done")
        except Exception as error:
            self.status.configure(text="Could not process image")
            messagebox.showerror("Captioning error", str(error))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/features_best.pt")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = tk.Tk()
    try:
        CaptionApp(root, args.checkpoint, device)
    except Exception as error:
        root.destroy()
        raise SystemExit(f"Could not start GUI: {error}")
    root.mainloop()


if __name__ == "__main__":
    main()
