"""Write a small ray-traced scene in Nerfstudio format, to test memory without real data.

GPU memory depends on the image size and the number of cameras, not on the
content, so a scene with the size of a real one is enough to check that an edit
fits. The scene is a textured ball on a checkered floor, seen from a ring of cameras.

Usage: python make_synthetic_scene.py <output_dir> <width> <height> <num_images>
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

BALL_RADIUS = 0.8
FLOOR_Z = -0.8


def camera_to_world(position):
    """OpenGL camera (x right, y up, looking along -z) at ``position``, aimed at the origin."""
    forward = -position / np.linalg.norm(position)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    matrix = np.eye(4)
    matrix[:3, 0] = right
    matrix[:3, 1] = up
    matrix[:3, 2] = -forward
    matrix[:3, 3] = position
    return matrix


def render(c2w, width, height, focal):
    ys, xs = np.meshgrid(np.arange(height) + 0.5, np.arange(width) + 0.5, indexing="ij")
    directions = np.stack(
        [(xs - width / 2) / focal, -(ys - height / 2) / focal, -np.ones_like(xs)], axis=-1
    )
    directions = directions @ c2w[:3, :3].T
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    origin = c2w[:3, 3]

    # Sky.
    sky = np.clip(directions[..., 2:3] * 0.5 + 0.5, 0.0, 1.0)
    image = (1.0 - sky) * np.array([0.8, 0.8, 0.85]) + sky * np.array([0.3, 0.5, 0.9])

    # Floor.
    dz = directions[..., 2]
    hits_floor = dz < -1e-3
    t_floor = np.where(hits_floor, (FLOOR_Z - origin[2]) / np.where(hits_floor, dz, -1.0), np.inf)
    hits_floor = hits_floor & (t_floor < 12.0)
    points = origin + np.where(hits_floor, t_floor, 0.0)[..., None] * directions
    checker = (np.floor(points[..., 0] * 2) + np.floor(points[..., 1] * 2)) % 2
    floor_color = np.where(checker[..., None] > 0.5, np.array([0.75, 0.7, 0.6]), np.array([0.35, 0.3, 0.25]))
    image = np.where(hits_floor[..., None], floor_color, image)

    # Ball, always in front of the floor behind it.
    b = (directions * origin).sum(axis=-1)
    discriminant = b**2 - (np.dot(origin, origin) - BALL_RADIUS**2)
    hits_ball = discriminant > 0.0
    t_ball = -b - np.sqrt(np.maximum(discriminant, 0.0))
    normals = (origin + t_ball[..., None] * directions) / BALL_RADIUS
    pattern = 0.5 + 0.5 * np.sin(9.0 * normals[..., 0]) * np.sin(9.0 * normals[..., 1] + 4.0 * normals[..., 2])
    shade = 0.55 + 0.45 * np.clip(normals @ np.array([0.4, 0.3, 0.866]), 0.0, 1.0)
    ball_color = np.stack([0.85 * np.ones_like(pattern), 0.25 + 0.5 * pattern, 0.2 * pattern], axis=-1)
    image = np.where(hits_ball[..., None], ball_color * shade[..., None], image)
    return (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


def main():
    output_dir = Path(sys.argv[1])
    width, height, num_images = (int(value) for value in sys.argv[2:5])
    (output_dir / "images").mkdir(parents=True, exist_ok=True)

    focal = 0.9 * max(width, height)
    frames = []
    for i in range(num_images):
        angle = 2.0 * np.pi * i / num_images
        elevation = 0.35 + 0.25 * np.sin(5.0 * angle)
        position = 3.0 * np.array(
            [np.cos(angle) * np.cos(elevation), np.sin(angle) * np.cos(elevation), np.sin(elevation)]
        )
        c2w = camera_to_world(position)
        file_path = f"images/frame_{i + 1:05d}.png"
        Image.fromarray(render(c2w, width, height, focal)).save(output_dir / file_path)
        frames.append({"file_path": file_path, "transform_matrix": c2w.tolist()})

    transforms = {
        "camera_model": "OPENCV",
        "w": width, "h": height,
        "fl_x": focal, "fl_y": focal,
        "cx": width / 2, "cy": height / 2,
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": frames,
    }
    (output_dir / "transforms.json").write_text(json.dumps(transforms, indent=2))
    print(f"wrote {num_images} images of {width}x{height} to {output_dir}")


if __name__ == "__main__":
    main()
