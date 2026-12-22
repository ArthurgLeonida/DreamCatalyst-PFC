"""Check that the memory changes leave the editing gradient as it was.

``run`` executes DC (final configuration) for a short edit on small synthetic
images and saves, per iteration, the loss, the gradient that reaches the image
and the masks. The version of ``dc`` tested is the one on PYTHONPATH, so the same
script runs the original code and the new one:

    PYTHONPATH=<old repo>/nerfstudio python compare_dc.py run old_a.pt
    PYTHONPATH=<old repo>/nerfstudio python compare_dc.py run old_b.pt
    PYTHONPATH=<new repo>/nerfstudio python compare_dc.py run new.pt
    python compare_dc.py compare old_a.pt old_b.pt new.pt

The second run of the old code measures how much it differs from itself (GPU
non-determinism); the new code must not differ by more than that, or by more
than a rounding-level tolerance. The images are small because the old code does
not fit in 16 GB at full size.
"""

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

ITERATIONS = 20  # the schedules span the run, so STG is on for most of it
VIEWS = 2
SIZE = 256
TOLERANCE = 1e-4  # relative


def smooth_image(seed):
    generator = torch.Generator().manual_seed(seed)
    coarse = torch.rand(1, 3, 8, 8, generator=generator)
    return F.interpolate(coarse, size=(SIZE, SIZE), mode="bicubic", align_corners=False).clamp(0.0, 1.0)


def run(output_path):
    import dc.dc
    from dc.dc import DC, DCConfig
    from dc.method_config import DC_CUSTOM_PARAMS

    print(f"dc package: {dc.dc.__file__}")
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda:0")
    guidance = DC(
        DCConfig(
            sd_pretrained_model_or_path="timbrooks/instruct-pix2pix",
            src_prompt="a photo of a face",
            tgt_prompt="Turn him into the Tolkien Elf",
            guidance_scale=7.5,
            device=device,
            max_iteration=ITERATIONS,
            **DC_CUSTOM_PARAMS,
        )
    )

    sources = [smooth_image(view).to(device) for view in range(VIEWS)]
    torch.manual_seed(0)
    with torch.no_grad():
        source_latents = [guidance.encode_image(image) for image in sources]
        source_conditions = [guidance.encode_src_image(image).latent_dist.mode() for image in sources]

    records = []
    for iteration in range(ITERATIONS):
        view = iteration % VIEWS
        image = (0.8 * sources[view] + 0.2 * smooth_image(100 + iteration).to(device)).requires_grad_(True)
        torch.manual_seed(1000 + iteration)
        result = guidance(
            tgt_x0=guidance.encode_image(image),
            src_x0=source_latents[view],
            src_encoded=source_conditions[view],
            return_dict=True,
            step=iteration,
            current_spot=view,
        )
        result["loss"].backward()
        records.append(
            {
                "loss": result["loss"].detach().cpu().reshape(1),
                "image gradient": image.grad.cpu(),
                "latent gradient": result["grad"].detach().cpu(),
                "edit mask": result["grad_mask"].detach().cpu(),
                "preservation mask": result["preservation_mask"].detach().cpu(),
                "stg scale": torch.tensor([float(result["stg_scale"])]),
            }
        )
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3
    torch.save({"records": records, "peak_gb": peak_gb, "package": dc.dc.__file__}, output_path)
    print(f"peak memory at {SIZE}x{SIZE}: {peak_gb:.2f} GB")


def largest_difference(a, b, key):
    """Largest relative L2 difference of one quantity over the iterations."""
    worst = 0.0
    for record_a, record_b in zip(a["records"], b["records"]):
        reference = record_a[key].double()
        difference = (record_b[key].double() - reference).norm().item()
        worst = max(worst, difference / max(reference.norm().item(), 1e-12))
    return worst


def compare(old_a_path, old_b_path, new_path):
    old_a, old_b, new = (torch.load(path) for path in (old_a_path, old_b_path, new_path))
    if max(record["stg scale"].item() for record in old_a["records"]) <= 0.0:
        raise SystemExit("STG never ran: the test does not cover the full method")

    if old_a["package"] == new["package"]:
        raise SystemExit(f"Both versions came from {new['package']}: check PYTHONPATH")

    print(f"original: {old_a['package']}")
    print(f"new:      {new['package']}")
    passed = True
    print(f"{'quantity':<20}{'old vs old':>14}{'old vs new':>14}")
    for key in old_a["records"][0]:
        noise = largest_difference(old_a, old_b, key)
        change = largest_difference(old_a, new, key)
        ok = change <= max(3.0 * noise, TOLERANCE)  # False for NaN as well
        passed = passed and ok
        print(f"{key:<20}{noise:>14.2e}{change:>14.2e}  {'ok' if ok else 'DIFFERENT'}")
    print(f"peak memory at {SIZE}x{SIZE}: old {old_a['peak_gb']:.2f} GB, new {new['peak_gb']:.2f} GB")
    print("SAME RESULT: PASS" if passed else "SAME RESULT: FAIL")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == "compare":
        compare(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
