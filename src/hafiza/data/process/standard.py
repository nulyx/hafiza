"""Run all steps that turn a raw head scan into a standard brain volume."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

from hafiza.data.process.align import align, similarity
from hafiza.data.process.brain import BrainExtractor
from hafiza.data.process.intensity import correct_bias, match_tissues
from hafiza.data.process.load import load_scan
from hafiza.progress import tqdm

# Radiata scans reach 0.67 or more. Lower values mean that a step has failed.
MIN_SIMILARITY = 0.6


@dataclass(frozen=True)
class Quality:
    head_volume: float
    similarity: float


def stay_in_background() -> None:
    """Use at most half of the processor and let other programs go first."""
    threads = max(1, (os.cpu_count() or 2) // 2)
    torch.set_num_threads(threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    if hasattr(os, "nice"):
        os.nice(10)


def build_template(paths: list[Path], target: Path) -> nib.Nifti1Image:
    """Save the average of some Radiata brains, which the raw scans are aligned to."""
    if not target.is_file():
        images = [nib.load(path) for path in paths]
        total = sum(np.asarray(image.dataobj, dtype=np.float32) for image in images)
        target.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(total / len(images), images[0].affine), target)
    return nib.load(target)


def standardize(
    path: Path, extractor: BrainExtractor, template: nib.Nifti1Image
) -> tuple[nib.Nifti1Image, Quality]:
    """Return the brain in the space and brightness of the Radiata scans."""
    image = load_scan(path)
    mask, head_volume = extractor(image)
    volume = image.get_fdata(dtype=np.float32)
    volume = match_tissues(correct_bias(volume, mask), mask)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    aligned = np.clip(align(volume, image.affine, template, device), 0, None)
    quality = Quality(head_volume, similarity(aligned, np.asarray(template.dataobj)))
    return nib.Nifti1Image(aligned, template.affine), quality


def standardize_all(
    scans: pd.DataFrame, root: Path, output: Path, template: nib.Nifti1Image, title: str
) -> pd.DataFrame:
    """Process every scan and add its new path and quality. Bad scans are left out.

    Finished scans are kept on disk, so an interrupted run continues where it stopped.
    """
    output.mkdir(parents=True, exist_ok=True)
    extractor = None
    rows, problems = [], []
    for scan in tqdm(scans.to_dict("records"), desc=title, unit="scan"):
        target = output / f"{scan['participant_id']}.nii.gz"
        # Written last, so it also marks a scan as finished.
        report = target.with_name(f"{scan['participant_id']}.json")
        if not report.is_file():
            extractor = extractor or BrainExtractor()
            try:
                volume, quality = standardize(root / scan["path"], extractor, template)
            except (ValueError, RuntimeError, AssertionError) as error:
                problems.append(f"{scan['participant_id']}: {str(error).strip()[-200:]}")
                continue
            nib.save(volume, target)
            report.write_text(json.dumps(asdict(quality)))
        quality = Quality(**json.loads(report.read_text()))
        if quality.similarity < MIN_SIMILARITY:
            problems.append(f"{scan['participant_id']}: bad alignment {quality.similarity:.2f}")
            continue
        rows.append(
            scan
            | {"path": str(target), "total_intracranial_volume": quality.head_volume}
            | {"similarity": round(quality.similarity, 3)}
        )
    for problem in problems:
        print(f"left out {problem}")
    return pd.DataFrame(rows)
