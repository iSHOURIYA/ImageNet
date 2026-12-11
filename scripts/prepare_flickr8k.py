import argparse
import csv
import random
from pathlib import Path


def main(args):
    random.seed(args.seed)
    image_dir = Path(args.images)
    captions = {}
    with open(args.captions, encoding="utf-8") as file:
        for line in file:
            key, caption = line.rstrip().split("\t", 1)
            image = key.split("#")[0]
            captions.setdefault(image, []).append(caption.strip())
    images = sorted(image for image in captions if (image_dir / image).exists())
    random.shuffle(images)
    n = len(images)
    splits = {image: "train" if i < int(.8 * n) else "val" if i < int(.9 * n) else "test" for i, image in enumerate(images)}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "caption", "split"])
        writer.writeheader()
        for image in sorted(images):
            for caption in captions[image]:
                writer.writerow({"image": image, "caption": caption, "split": splits[image]})
    print(f"wrote {sum(len(captions[i]) for i in images)} captions for {n} images to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--captions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=7)
    main(parser.parse_args())
