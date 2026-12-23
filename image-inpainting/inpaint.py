"""Jalankan satu metode pada citra dan mask baru (dipakai saat live demo).

python inpaint.py --image foto.jpg --mask mask.png --method telea --radius 5
python inpaint.py --image foto.jpg --mask mask.png --method diffusion --steps 10
"""
import argparse

import cv2

from methods import METHODS, PROMPT, SEED, diffusion, telea


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True, help="putih = area yang dihapus")
    parser.add_argument("--method", choices=METHODS, default="telea")
    parser.add_argument("--radius", type=int, default=3, help="khusus Telea")
    parser.add_argument("--steps", type=int, default=30, help="khusus diffusion")
    parser.add_argument("--guidance", type=float, default=7.5, help="khusus diffusion")
    parser.add_argument("--prompt", default=PROMPT, help="khusus diffusion")
    parser.add_argument("--seed", type=int, default=SEED, help="khusus diffusion")
    parser.add_argument("--output", default="output.png")
    args = parser.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        parser.error("citra atau mask tidak bisa dibaca")
    if mask.shape != image.shape[:2]:
        height, width = image.shape[:2]
        print(f"Mask {mask.shape[1]}x{mask.shape[0]} disesuaikan ke ukuran citra {width}x{height}")
        if abs(mask.shape[1] / mask.shape[0] - width / height) > 0.01 * width / height:
            print("Peringatan: rasio sisi mask dan citra berbeda, posisi lubang bisa bergeser")
        # nearest neighbor menjaga mask tetap hitam-putih, tanpa nilai abu-abu di tepi
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]

    if args.method == "telea":
        result = telea(image, mask, args.radius)
    elif args.method == "diffusion":
        result = diffusion(image, mask, args.steps, args.guidance, args.prompt, args.seed)
    else:
        result = METHODS[args.method](image, mask)
    if not cv2.imwrite(args.output, result):
        parser.error(f"gagal menyimpan {args.output}")
    print(f"Hasil disimpan ke {args.output}")


if __name__ == "__main__":
    main()
