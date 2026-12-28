"""Tkinter GUI for dog/cat image classification."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from Image_Edit import preprocess_image


MODEL_PATH = Path(__file__).with_name("DogCat_model.keras")
IMAGE_EXTENSIONS = (
    ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tif *.tiff *.webp"),
    ("All files", "*.*"),
)


class DogCatApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Dog or Cat Classifier")
        self.root.geometry("560x620")
        self.root.minsize(460, 560)

        self.model = None
        self.selected_image_path = None
        self.preview_image = None

        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        title = ttk.Label(
            main_frame,
            text="Dog / Cat Image Classifier",
            font=("TkDefaultFont", 16, "bold"),
        )
        title.pack(pady=(0, 12))

        self.preview_label = ttk.Label(
            main_frame,
            text="Choose a dog or cat photo",
            anchor=tk.CENTER,
            relief=tk.SUNKEN,
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True, pady=(0, 12))

        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)

        ttk.Button(
            button_frame,
            text="Choose Image",
            command=self.choose_image,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 6))

        self.classify_button = ttk.Button(
            button_frame,
            text="Classify",
            command=self.classify_image,
            state=tk.DISABLED,
        )
        self.classify_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(6, 0))

        self.result_label = ttk.Label(
            main_frame,
            text="Result will appear here",
            anchor=tk.CENTER,
            font=("TkDefaultFont", 13),
        )
        self.result_label.pack(pady=(14, 0))

    def choose_image(self):
        image_path = filedialog.askopenfilename(
            title="Choose a dog or cat photo",
            filetypes=IMAGE_EXTENSIONS,
        )
        if not image_path:
            return

        try:
            with Image.open(image_path) as image:
                image.verify()
            self.selected_image_path = Path(image_path)
            self._show_preview()
            self.classify_button.config(state=tk.NORMAL)
            self.result_label.config(text="Ready to classify")
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "Invalid image",
                f"The selected file could not be opened as an image.\n\n{error}",
            )

    def _show_preview(self):
        with Image.open(self.selected_image_path) as image:
            preview = image.convert("RGB")
            preview.thumbnail((460, 400), Image.Resampling.LANCZOS)
            self.preview_image = ImageTk.PhotoImage(preview)

        self.preview_label.config(image=self.preview_image, text="")

    def _load_model(self):
        if self.model is not None:
            return
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        try:
            from tensorflow import keras
        except ImportError as error:
            raise ImportError(
                "TensorFlow is required to run the classifier. "
                "Install it with 'pip install tensorflow'."
            ) from error

        self.model = keras.models.load_model(MODEL_PATH)

    def classify_image(self):
        if self.selected_image_path is None:
            return

        try:
            self._load_model()
            model_input = preprocess_image(self.selected_image_path, (224, 224))
            probability = float(self.model.predict(model_input, verbose=0)[0][0])
            label = "Dog" if probability >= 0.5 else "Cat"
            confidence = probability if label == "Dog" else 1.0 - probability
            self.result_label.config(
                text=f"{label} ({confidence * 100:.1f}% confidence)"
            )
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            messagebox.showerror("Classification failed", str(error))


def main():
    root = tk.Tk()
    app = DogCatApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
