import torch
from PIL import Image, ImageOps, ImageDraw
import torchvision.transforms as T


def mnist_input(fname=None, preview=False, device="cpu"):
    """
    If fname is given:
        loads image from file.
    If fname is None:
        opens drawing canvas.

    Returns:
        torch tensor shaped [1, 1, 28, 28]
        normalized exactly like MNIST.
    """

    if fname is None:
        img = _open_canvas()
    else:
        img = Image.open(fname)

    img = _to_mnist_image(img)

    if preview:
        img.resize((280, 280), Image.Resampling.NEAREST).show()

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.1307,), (0.3081,))
    ])

    X = transform(img).unsqueeze(0).to(device)
    return X


def _open_canvas():
    import tkinter as tk

    size = 280
    result = {"image": None}

    root = tk.Tk()
    root.title("Draw digit")

    canvas = tk.Canvas(root, width=size, height=size, bg="black")
    canvas.pack()

    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)

    def paint(event):
        r = 12
        x, y = event.x, event.y

        canvas.create_oval(
            x - r, y - r, x + r, y + r,
            fill="white",
            outline="white"
        )

        draw.ellipse(
            [x - r, y - r, x + r, y + r],
            fill=255
        )

    def done():
        result["image"] = img.copy()
        root.destroy()

    def clear():
        canvas.delete("all")
        draw.rectangle([0, 0, size, size], fill=0)

    canvas.bind("<B1-Motion>", paint)

    tk.Button(root, text="Use Digit", command=done).pack()
    tk.Button(root, text="Clear", command=clear).pack()

    root.mainloop()

    if result["image"] is None:
        raise ValueError("No digit was drawn.")

    return result["image"]


def _to_mnist_image(img):
    img = img.convert("L")

    # Make sure digit is white and background is black
    if _background_is_light(img):
        img = ImageOps.invert(img)

    # Remove weak noise
    img = img.point(lambda p: 255 if p > 40 else 0)

    bbox = img.getbbox()
    if bbox is None:
        raise ValueError("No digit found in image.")

    img = img.crop(bbox)

    # Resize digit to fit inside 20x20 box like MNIST
    w, h = img.size
    scale = 20.0 / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    final = Image.new("L", (28, 28), 0)

    left = (28 - new_w) // 2
    top = (28 - new_h) // 2

    final.paste(img, (left, top))

    return final


def _background_is_light(img):
    small = img.resize((1, 1))
    avg = small.getpixel((0, 0))
    return avg > 127