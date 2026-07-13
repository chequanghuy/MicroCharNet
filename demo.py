from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO


PLATE_TYPES = {
    0: "SQUARE",
    1: "LONG",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect license plates with YOLO26 and characters with MicroCharNet."
    )
    parser.add_argument("--image", required=True, help="Path to one input image.")
    parser.add_argument(
        "--plate_model",
        required=True,
        help="Path to the YOLO26 plate checkpoint.",
    )
    parser.add_argument(
        "--char_model",
        required=True,
        help="Path to the MicroCharNet checkpoint.",
    )
    parser.add_argument("--output", default="result.jpg", help="Output image path.")
    parser.add_argument("--device", default="0", help='Device: "0" or "cpu".')
    parser.add_argument("--plate-conf", type=float, default=0.25)
    parser.add_argument("--char-conf", type=float, default=0.25)
    parser.add_argument("--padding", type=float, default=0.01)
    return parser.parse_args()


def get_class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id)).upper()

    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id]).upper()

    return str(class_id).upper()


def calculate_font_scale(
    label: str,
    box: tuple[int, int, int, int],
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
    width_ratio: float = 0.85,
    height_ratio: float = 0.55,
    min_scale: float = 0.20,
    max_scale: float = 2.00,
) -> float:

    x1, y1, x2, y2 = box
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)

    (base_width, base_height), _ = cv2.getTextSize( label, font, 1.0, 1, )
    base_width = max(1, base_width)
    base_height = max(1, base_height)

    scale_by_width = (box_width * width_ratio) / base_width
    scale_by_height = (box_height * height_ratio) / base_height

    font_scale = min(scale_by_width, scale_by_height)
    return max(min_scale, min(font_scale, max_scale))


def draw_plate_label(
    image,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int] = (0, 255, 0),
) -> None:

    x1, y1, x2, y2 = box

    box_height = max(1, y2 - y1)
    font_scale = max(0.45, min(box_height / 70.0, 1.2))
    thickness = max(1, round(font_scale * 2))

    cv2.rectangle( image, (x1, y1), (x2, y2), color, 2, )
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize( label, font, font_scale, thickness, )
    text_y = max(text_height + baseline + 4, y1)
    cv2.rectangle( image, (x1, text_y - text_height - baseline - 4), (x1 + text_width + 6, text_y + 2), color, -1, )
    cv2.putText( image, label, (x1 + 3, text_y - baseline), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA, )


def draw_character_label(
    image,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int] = (255, 0, 0),
) -> None:
    x1, y1, x2, y2 = box
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = calculate_font_scale( label=label, box=box, width_ratio=0.85, height_ratio=0.55, min_scale=0.20, max_scale=1.50, )
    thickness = max(1, round(font_scale * 2))
    box_thickness = max(1, round(min(box_width, box_height) / 30))
    cv2.rectangle( image, (x1, y1), (x2, y2), color, box_thickness, )
    (text_width, text_height), baseline = cv2.getTextSize( label, font, font_scale, thickness, )
    text_x = x1 + max(0, (box_width - text_width) // 2)

    if y1 >= text_height + baseline + 4:
        text_y = y1 - 3
        background_top = text_y - text_height - baseline - 2
        background_bottom = text_y + 2
    else:
        text_y = y1 + text_height + baseline + 2
        background_top = y1
        background_bottom = min(y2, text_y + 2)

    background_left = max(0, text_x - 2)
    background_right = min( image.shape[1] - 1, text_x + text_width + 2, )
    background_top = max(0, background_top)
    background_bottom = min( image.shape[0] - 1, background_bottom, )

    cv2.rectangle( image, (background_left, background_top), (background_right, background_bottom), color, -1, )
    cv2.putText( image, label, (text_x, text_y - baseline), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA, )


def main() -> None:
    args = parse_args()

    image_path = Path(args.image)
    plate_model_path = Path(args.plate_model)
    char_model_path = Path(args.char_model)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not plate_model_path.is_file():
        raise FileNotFoundError(
            f"Plate checkpoint not found: {plate_model_path}"
        )

    if not char_model_path.is_file():
        raise FileNotFoundError(
            f"Character checkpoint not found: {char_model_path}"
        )

    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    plate_model = YOLO(str(plate_model_path))
    char_model = YOLO(str(char_model_path))

    result_image = image.copy()
    image_height, image_width = image.shape[:2]

    plate_result = plate_model.predict( source=image, imgsz=640, conf=args.plate_conf, device=args.device, verbose=False, )[0]

    if plate_result.boxes is None or len(plate_result.boxes) == 0:
        print("No license plate detected.")

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), result_image)

        print(f"Saved result to: {output_path}")
        return

    plate_boxes = plate_result.boxes.xyxy.cpu().numpy()
    plate_classes = plate_result.boxes.cls.int().cpu().numpy()
    plate_scores = plate_result.boxes.conf.cpu().numpy()

    for plate_index, (plate_box, plate_class, plate_score) in enumerate( zip(plate_boxes, plate_classes, plate_scores), start=1, ):
        x1, y1, x2, y2 = plate_box

        pad_x = (x2 - x1) * args.padding
        pad_y = (y2 - y1) * args.padding

        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 - pad_y))
        x2 = min(image_width, int(x2 + pad_x))
        y2 = min(image_height, int(y2 + pad_y))

        plate_crop = image[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue

        plate_type = PLATE_TYPES.get( int(plate_class), f"CLASS_{int(plate_class)}", )
        draw_plate_label( result_image, (x1, y1, x2, y2), plate_type, )
        char_result = char_model.predict( source=plate_crop, imgsz=128, conf=args.char_conf, device=args.device, verbose=False, )[0]

        if char_result.boxes is None or len(char_result.boxes) == 0:
            print(
                f"Plate {plate_index}: {plate_type}, "
                "no characters detected."
            )
            continue

        char_boxes = char_result.boxes.xyxy.cpu().numpy()
        char_classes = char_result.boxes.cls.int().cpu().numpy()
        char_scores = char_result.boxes.conf.cpu().numpy()

        detected_labels: list[str] = []

        for char_box, class_id, score in zip( char_boxes, char_classes, char_scores, ):
            cx1, cy1, cx2, cy2 = map(int, char_box)
            label = get_class_name( char_result.names, int(class_id), )
            detected_labels.append(label)
            global_box = ( x1 + cx1, y1 + cy1, x1 + cx2, y1 + cy2, )
            draw_character_label(result_image,global_box,label,)

        print( f"Plate {plate_index}: " f"type={plate_type}, " f"confidence={float(plate_score):.4f}, " f"characters={detected_labels}" )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(output_path), result_image):
        raise RuntimeError(f"Cannot save result to: {output_path}")

    print(f"Saved result to: {output_path}")


if __name__ == "__main__":
    main()