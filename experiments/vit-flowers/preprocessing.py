"""Image transforms shared by training and inference.

Eval uses resize-then-center-crop so the reported test accuracy and the sample
predictions see the same pixels.
"""

from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)


def image_size_from_processor(image_processor) -> int | tuple[int, int]:
    size = getattr(image_processor, "size", None) or {}
    if "shortest_edge" in size:
        return size["shortest_edge"]
    if "height" in size and "width" in size:
        return (size["height"], size["width"])
    return 224


def build_transforms(image_processor, is_training: bool):
    img_size = image_size_from_processor(image_processor)
    if getattr(image_processor, "image_mean", None) and image_processor.image_std:
        normalize = Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
    else:
        normalize = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if is_training:
        return Compose(
            [
                RandomResizedCrop(img_size),
                RandomHorizontalFlip(),
                ToTensor(),
                normalize,
            ]
        )

    if isinstance(img_size, int):
        resize_size = int(img_size / 0.875)
    else:
        resize_size = tuple(int(side / 0.875) for side in img_size)
    return Compose(
        [
            Resize(resize_size),
            CenterCrop(img_size),
            ToTensor(),
            normalize,
        ]
    )
